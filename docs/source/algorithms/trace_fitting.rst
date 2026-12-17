=============
Trace Fitting
=============

Trace Positions
---------------

This algorithm identifies echelle orders on the detector using high-SNR fiber flats.
It assumes only one fiber is illuminated at a time and that orders are oriented approximately along the horizontal (x) axis.

The procedure is:

1. Set negative pixels to 0. Take the 7 columns around the image center, median filter them over 3 × 3 pixels and take their median, which gives one cross-dispersion (y) profile.
2. Crop the profile to the orders with ``xdisp_range = (y_start, y_end)``, and interpolate over its bad pixels.
3. Find the integer peak locations in the profile with `scipy.signal.find_peaks <https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html>`_, with a minimum prominence of ``prominence_factor`` times the profile's maximum.
4. For each trace, fit a Gaussian plus a constant background to the cross-dispersion profile of the center column, in a window of ``window_size`` / 2 pixels on each side of the peak. Only the good pixels (``dq == 0``) enter the fit. The Gaussian gives the trace's center and FWHM in that column.
5. Step left (toward smaller x) one column at a time and fit each column the same way, seeded at the last accepted center. A center that moves more than ``window_size`` / 2 pixels from its seed is rejected, which keeps the walk from hopping to the next order.
6. Repeat step 5 stepping right (toward larger x).
7. Drop the columns whose summed flux in the fit window is below ``min_flux_frac`` times the trace's largest windowed flux.
8. Fit a polynomial of degree ``deg_pos`` to the remaining centers as a function of x.
9. Repeat steps 4-8 for all traces.

The output holds, for each fiber and order, the measured Gaussian centers (``POS_MEAS``) and FWHMs (``FWHM``) in every column, NaN where a column wasn't measured or was dropped, and the polynomial (``COEFF_POS``) and its value in every column (``POS``). The FWHMs are not fit with a polynomial.

Documentation
+++++++++++++

The trace positions are fit by :class:`~hispecdrp.primitives.trace_fitting.tracepos_primitive.TracePositionPrimitive`.

Trace Profiles
--------------

High SNR fiber flats are used to determine the trace profiles. Currently this algorithm simply converts the input fiber flat data into a :py:class:`~hispecdrp.datamodels.traceprof.TraceProfModel`.

Documentation
+++++++++++++

The trace profiles are made by :class:`~hispecdrp.primitives.trace_fitting.traceprof_primitive.TraceProfilePrimitive`.