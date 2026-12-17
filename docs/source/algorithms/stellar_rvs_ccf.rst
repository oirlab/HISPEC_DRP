=================
Stellar RVs (CCF)
=================

The RV of a star is measured by cross-correlating its L2 spectrum with a line mask (see :doc:`stellar_line_masks`). Each order is cut into chunks, the CCF of each chunk is fit with a Gaussian to give the chunk's RV, and the chunk RVs are averaged into the RV of the exposure. The HISPEC line mask generation and cross-correlation routines draw on the heritage of the KPF and SPIRou pipelines.

The CCF
-------

At a trial velocity :math:`v`, a mask line with rest wavelength :math:`\lambda_j` lands at

.. math::

   \lambda_j(v) = \lambda_j \, \frac{1 + v/c}{1 + v_\mathrm{bc}/c},

where :math:`v_\mathrm{bc}` is the barycentric velocity (``vel_bc``, by default ``meta.target_barycentric_velocity``). The CCF of a chunk is the weighted mean of the spectrum's flux :math:`F_j(v)` at its lines,

.. math::

   C(v) = \frac{\sum_j w_j F_j(v)}{\sum_j w_j},

with the mask weights :math:`w_j`, the line depths. The weights are not divided by the flux variance, so a line has the same weight at every signal-to-noise. Where the star's lines and the mask line up, the CCF has a minimum.

.. figure:: /_static/images/algorithms/stellar_rv_ccf_mask_shift.svg
   :width: 100%

   Left: the mask lines, shifted to three trial velocities, read the spectrum at the dots. Right: the weighted mean of those fluxes is one point of the CCF, which is deepest at the star's velocity :math:`v_\star`.

The CCF is computed on a velocity grid centered on ``ccf_input_velocity``, or the Gaia RV when that is None, or 0 when neither is set. The grid runs to ± (``vel_half_window`` + vsini) about the center, by default ± 10 km/s plus vsini, in steps of ``vel_step``, by default 40 m/s.

Line Width
^^^^^^^^^^

``mask_line_width`` sets the width of every mask line:

- ``"delta"`` (the default) makes each line a delta function. :math:`F_j(v)` is the spectrum at the line's shifted center.
- A number is the full width in km/s of a tophat centered on each line. :math:`F_j(v)` is the mean of the spectrum over the line's shifted edges, from the exact integral of the interpolated spectrum.

Interpolation
^^^^^^^^^^^^^

A line falls between pixels, so the spectrum is interpolated to read it at sub-pixel positions. ``mask_interp`` chooses how:

- ``"spline"`` (the default): One not-a-knot cubic spline runs through the usable pixels of each order. Each chunk uses the lines that land in it at the grid center for the whole grid. The error of a line's flux is the linearly interpolated pixel error at its center.
- ``"linear"``: linear interpolation between the chunk's own pixels.
- ``"lanczos"``: renormalized Lanczos-3 interpolation of the chunk's own pixels.

With ``"linear"`` and ``"lanczos"``, a line's flux is a weighted sum of pixel values, :math:`F_j = \sum_m L^{(j)}_m D_m`. The CCF error is propagated exactly, :math:`\sigma_C = \sqrt{\sum_m c_m^2 \sigma_m^2}`, with :math:`c_m = \sum_j w_j L^{(j)}_m / \sum_j w_j`, so lines that share pixels are counted together.

.. figure:: /_static/images/algorithms/stellar_rv_line_sampling.svg
   :width: 100%

   Left: a delta line reads the interpolated spectrum at its shifted center, and the three interpolants give slightly different values. Right: a tophat line takes the mean of the interpolated spectrum over its width.

Chunks
------

``chunk_mode`` sets how each order is cut into chunks, each of which gives one RV:

- ``"order"`` (the default): The whole order is one chunk, with all of its lines.
- ``"lbl"`` (line by line): Each mask line is its own chunk. A line's chunk holds only that line and the pixels of the band it covers over the velocity grid, its observed wavelength at the grid center ± the grid's half width. The bands of lines closer than the grid's full width overlap, and those lines share pixels, but each chunk's CCF uses only its own line.

In both modes, the 8 pixels at each end of the order are never used, to avoid possible edge artifacts. A chunk is skipped when it has fewer than ``ccf_min_good_pixels`` (default 9) good pixels, and in ``"lbl"`` mode also when its band runs off the usable pixels.

.. figure:: /_static/images/algorithms/stellar_rv_chunk_modes.svg
   :width: 100%

   Top: in ``"order"`` mode the whole order is one chunk. Bottom: in ``"lbl"`` mode each line's chunk (shaded) is the band the line covers over the velocity grid, and the bands of close lines overlap. The hatched pixels at the ends of the order are never used.

The Gaussian Fit
----------------

The CCF of each chunk is fit once with a Gaussian plus a constant offset (:func:`~hispecdrp.primitives.utils.ccf.ccf_fitting.calc_ccf_metrics`). The CCF is negated, so the line is a peak, and fit with the emission-line fitter of :doc:`emission_line_fitting` without weights. The fit starts at the grid center, and its center may move up to 10% of the grid's full width from there. Its FWHM is free, within 0.2 to 5 times a starting value from the second moment of the CCF. The chunk's RV is the center of the Gaussian.

The RV error comes from the photon noise of the CCF, not from the fit. Over the points within :math:`\pm 0.425` FWHM of the RV,

.. math::

   \sigma_\mathrm{RV}^{-2} = \sum_i \frac{(\mathrm{d}C/\mathrm{d}v)_i^2}{N_\mathrm{sp}\, \sigma_{C,i}^2}, \qquad N_\mathrm{sp} = \max\left(\frac{\Delta v_\mathrm{pix}}{\Delta v_\mathrm{grid}},\ 1\right),

where :math:`\Delta v_\mathrm{pix}` is the median pixel width of the chunk in velocity and :math:`\Delta v_\mathrm{grid}` is ``vel_step``. The factor :math:`N_\mathrm{sp}` accounts for the CCF points being correlated when the grid is finer than a pixel. A noiseless spectrum gives an RV error of 0.

.. figure:: /_static/images/algorithms/stellar_rv_gaussian_fit.svg
   :width: 90%

   A made-up CCF and its Gaussian fit. The RV is the center of the Gaussian. Only the shaded points enter the RV error.

Combining the Chunks
--------------------

The RV of the exposure is the mean of the chunk RVs :math:`v_i`, weighted by each chunk's ``WEIGHT`` :math:`W_i`, the summed mask weight of the lines in the chunk at the grid center:

.. math::

   v = \frac{\sum_i W_i v_i}{\sum_i W_i}, \qquad \sigma_v = \max\left( \frac{\sqrt{\sum_i W_i^2 \sigma_i^2}}{\sum_i W_i},\ \frac{\mathrm{MAD}(v_i)}{\sqrt{N}} \right),

over the :math:`N` chunks with a finite RV and RV error and a positive weight. Here MAD is the median absolute deviation scaled to a standard deviation. In ``"order"`` mode the chunks are the orders, and in ``"lbl"`` mode they are the individual lines.

With ``rv_outlier_sigma`` set, a chunk is also rejected when :math:`|v_i - \mathrm{median}(v)| > k \max(\mathrm{MAD}, \sigma_i)`, with :math:`k` = ``rv_outlier_sigma``. The default, None, rejects none. The chunks used have ``INLIER`` = 1.

The weights are fixed on purpose. Every line can have its own RV bias, and the per-line bias is larger than the precision of HISPEC. A change in the relative weights of the lines between exposures changes the mix of biases, which adds a systematic RV change. So the chunk weights come from the mask, not from the RV errors, and they stay the same at every RV and signal-to-noise. The lines themselves are also the same at every epoch: only lines that stay fully on the detector over the largest barycentric motion at Maunakea (31 km/s), centered on the star's systemic velocity, are used (see :doc:`stellar_line_masks`). A line used in some exposures and not in others would add or remove its own bias, so this keeps the RVs consistent and is part of mitigating line-dependent systematics. For RVs that can be compared across exposures, use the same mask, the same line parameters and the same ``rvsys`` for every exposure of a star.

CCF Metrics
-----------

Besides the RV, one metric is measured from the CCF of each chunk: the bisector inverse slope.

Bisector Inverse Slope
^^^^^^^^^^^^^^^^^^^^^^

The **line bisector** of a CCF is the midpoint of the CCF's two flanks at each level between its continuum and its minimum. The continuum is the mean of the CCF's first and last points. At 99 levels, from 1% to 99% of the depth, the blue and red flanks are found by linear interpolation outward from the minimum, and their mean velocity is the bisector.

The **bisector inverse slope** (BIS, Queloz et al. 2001) is

.. math::

   \mathrm{BIS} = v_\mathrm{shallow} - v_\mathrm{core},

where :math:`v_\mathrm{shallow}` is the mean bisector over 10–40% of the depth and :math:`v_\mathrm{core}` the mean over 55–90%. ``BIS_ERR`` is propagated from the CCF errors. The bisector and the BIS describe the shape of the CCF. They are not used to measure the RV.

.. figure:: /_static/images/algorithms/stellar_rv_bisector.svg
   :width: 100%

   Left: the midpoints of an asymmetric CCF at several levels form its bisector. Right: the same bisector stretched in velocity. The BIS is the difference of its means in the shallow and core regions.

Output Tables
-------------

The primitive writes two tables to the output L2 model for the star's fiber.

``RVCCF_FIB#`` has one row per chunk:

- ``RV``, ``RV_ERR``: the chunk's RV and its error, in m/s.
- ``WEIGHT``: the summed mask weight of the chunk's lines.
- ``ORDER``: the echelle order of the chunk.
- ``WAVELENGTH``: the chunk's center in µm: the line's observed wavelength in ``"lbl"`` mode, and the middle of the order in ``"order"`` mode.
- ``WL_LO``, ``WL_HI``: the lowest and highest wavelengths of the chunk's pixels, in µm.
- ``BIS``, ``BIS_ERR``: the bisector inverse slope of the chunk's CCF and its error, in m/s.
- ``INLIER``: 1 if the chunk was used in the combined RV, else 0.
- ``CHUNK_ID``: the index of the chunk in the exposure.
- ``N_GOOD``: the number of good pixels in the chunk.
- ``V_MIN``, ``V_MAX``, ``V_STEP``, ``N_VEL``: the first and last velocity of the CCF grid, its step in m/s and its number of points.
- ``CCF``: the negated CCF of the chunk, which peaks at the RV.

The schema of the table also has ``MBJDW``, ``BERVW``, ``RESOLUTION``, ``TELL_ABS``, ``RV_ABS`` and ``RV_ABS_ERR``, which the line-mask CCF doesn't fill yet.

``RVCCFAVG_FIB#`` has one row, with the combined ``RV`` and ``RV_ERR`` in m/s and the mean ``WAVELENGTH`` of the chunks used, in µm. Its ``MBJDW``, ``BERVW``, ``RESOLUTION``, ``TELL_ABS``, ``RV_ABS`` and ``RV_ABS_ERR`` are not computed yet and are NaN.

Documentation
-------------

The RVs are measured by :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`. The figures on this page are made by ``docs/scripts/make_stellar_rv_figures.py``.

References
----------

- KPF mask-line algorithm (``alg_rv_mask_line.py``): https://github.com/Keck-DataReductionPipelines/KPF-Pipeline/blob/81609b0ac0ab6d12536fb771bfdd0112001340c3/modules/radial_velocity/src/alg_rv_mask_line.py
- KPF masking algorithms (``alg.py``): https://github.com/Keck-DataReductionPipelines/KPF-Pipeline/blob/81609b0ac0ab6d12536fb771bfdd0112001340c3/modules/radial_velocity/src/alg.py
- KPF radial_velocity module: https://github.com/Keck-DataReductionPipelines/KPF-Pipeline/tree/81609b0ac0ab6d12536fb771bfdd0112001340c3/modules/radial_velocity/src
- spirou-ccf helper library (``spiroulib.py``): https://github.com/edermartioli/spirou-ccf/blob/main/spiroulib.py
- spirou-ccf example masks: https://github.com/edermartioli/spirou-ccf/tree/main/ccf_masks
