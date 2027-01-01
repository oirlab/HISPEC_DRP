=============
Trace Fitting
=============

Trace Positions
---------------

This algorithm identifies echelle orders on the detector using high-SNR fiber flats.
It assumes only one fiber is illuminated at a time and that orders are oriented approximately along the vertical (y) axis, as in HISPEC data (see :doc:`../data_products/data_format`). A frame with ``meta.orders_are_vertical`` set to False is transposed first.

The procedure is:

1. Set negative pixels to 0. Take the 7 rows around the image center, median filter them over 3 × 3 pixels and take their median, which gives one cross-dispersion (x) profile.
2. Crop the profile to the orders with ``xdisp_range = (x_start, x_end)``, and interpolate over its bad pixels.
3. Find the integer peak locations in the profile with `scipy.signal.find_peaks <https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html>`_, with a minimum prominence of ``prominence_factor`` times the profile's maximum.
4. For each trace, fit a Gaussian plus a constant background to the cross-dispersion profile of the center row, in a window of ``window_size`` / 2 pixels on each side of the peak. Only the good pixels (``dq == 0``) enter the fit. The Gaussian gives the trace's center and FWHM in that row.
5. Step down (toward smaller y) one row at a time and fit each row the same way, seeded at the last accepted center. A center that moves more than ``window_size`` / 2 pixels from its seed is rejected, which keeps the walk from hopping to the next order.
6. Repeat step 5 stepping up (toward larger y).
7. Drop the rows whose summed flux in the fit window is below ``min_flux_frac`` times the trace's largest windowed flux.
8. Fit a polynomial of degree ``deg_pos`` to the remaining centers as a function of y.
9. Repeat steps 4-8 for all traces.

The output holds, for each fiber and order, the measured Gaussian centers (``POS_MEAS``) and FWHMs (``FWHM``) in every row, NaN where a row wasn't measured or was dropped, and the polynomial (``COEFF_POS``) and its value in every row (``POS``). The FWHMs are not fit with a polynomial.

Documentation
+++++++++++++

The trace positions are fit by :class:`~hispecdrp.primitives.trace_fitting.tracepos_primitive.TracePositionPrimitive`.

Trace Profiles
--------------

High SNR fiber flats are used to determine the trace profiles. Currently this algorithm simply converts the input fiber flat data into a :py:class:`~hispecdrp.datamodels.traceprof.TraceProfModel`.

Documentation
+++++++++++++

The trace profiles are made by :class:`~hispecdrp.primitives.trace_fitting.traceprof_primitive.TraceProfilePrimitive`.