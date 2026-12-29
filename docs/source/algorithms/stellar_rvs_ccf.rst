=================
Stellar RVs (CCF)
=================

The RV of a star is measured by cross-correlating its L2 spectrum with a line mask (see :doc:`stellar_line_masks`). A CCF is computed for each order or for each line individually, depending on ``chunk_mode`` (see below), and a final averaged RV and CCF are computed from the individual chunks.

The CCF
-------

The computed CCF represents the average stellar line shape in velocity space. The mask lines are shifted by a grid of trial velocities, and the spectrum is read at each line's shifted center. The CCF is the weighted mean of those fluxes, with the line depths as weights.

At a trial velocity :math:`v`, a mask line with rest wavelength :math:`\lambda_{j}` lands at

.. math::

   \lambda_j'(v) = \lambda_{j} \, \frac{1 + v/c}{1 + v_\mathrm{BERV}/c},

where :math:`v_\mathrm{BERV}` is the barycentric velocity. The CCF of a chunk is the weighted mean of the spectrum's flux :math:`F_j(v)` at its lines,

.. math::

   CCF(v) = \frac{\sum_j w_j F_j(v)}{\sum_j w_j},

with the mask weights :math:`w_j`, which are the line depths relative to each line's local continuum. The weights are not divided by the flux variance, so a line has the same weight at every signal-to-noise.

.. figure:: /_static/images/algorithms/stellar_rv_ccf_mask_shift.svg
   :width: 100%

The CCF is computed on a velocity grid centered on ``ccf_input_velocity``, or the Gaia RV when that is None, or 0 when neither is set. The grid runs from ± ``vel_half_window=10 km/s`` about the center in steps of ``vel_step=40 m/s``. ``vel_half_window`` is further increased by :math:`v_{rot}\sin(i)` to cover rotationally broadened lines.

Line Width
^^^^^^^^^^

``mask_line_width`` sets the width of every mask line:

- ``"delta"`` (the default) makes each line a delta function. :math:`F_j(v)` is the spectrum at the line's shifted center.

- If ``mask_line_width`` is a number, it is the full width in km/s of a tophat centered on each line. :math:`F_j(v)` is the mean of the spectrum over the line's shifted edges, from the exact integral of the interpolated spectrum. ``mask_line_width`` is typically the size of a detector pixel to mitigate aliasing from discretely sampling the spectrum and produces a smoother, but wider CCF. The median pixel sizes for HISPEC are approximately 0.6 km/s for BSPEC and 1 km/s for RSPEC.

Interpolation
^^^^^^^^^^^^^

A line falls between pixels, so the spectrum is interpolated to read it at sub-pixel positions. ``mask_interp`` chooses how:

- ``"spline"`` (the default): One not-a-knot cubic spline runs through the usable pixels of each order. Each chunk uses the lines that land in it at the grid center for the whole grid.
- ``"linear"``: linear interpolation between the chunk's own pixels.
- ``"lanczos"``: renormalized Lanczos-3 interpolation of the chunk's own pixels.

For every ``mask_interp``, the variance of a line's flux, :math:`\sigma_j^2`, is the pixel variance linearly interpolated at the line's shifted center, for tophat lines too. The CCF error is :math:`\sigma_C = \sqrt{\sum_j w_j^2 \sigma_j^2} / \sum_j w_j`. It does not change the CCF or the Gaussian fit. It only sets the RV and FWHM errors (see `RV and FWHM Errors from CCF`_) and ``BIS_ERR`` (see `CCF Metrics`_).

.. figure:: /_static/images/algorithms/stellar_rv_line_sampling.svg
   :width: 100%

Chunks
------

``chunk_mode`` sets how the data spectrum is cut into chunks, each of which gives one RV:

- ``"order"`` (the default): The whole order is one chunk, with all of its kept lines and all of its good pixels.
- ``"lbl"`` (line by line): Each kept line is its own chunk, with the pixels of its window plus the good pixels the interpolation kernel reaches past each end of the window (1 for ``"linear"``, 3 for ``"lanczos"``). The window's first and last pixels sit up to a pixel inside its edges, so without these a line shifted to the ends of the grid would fall off the chunk.

The window of a line is the wavelength range it covers over the velocity grid. In either mode, a line is kept only when every pixel in its window is good (``dq=0``).

.. figure:: /_static/images/algorithms/stellar_rv_chunk_modes.svg
   :width: 100%

   Top: in ``"order"`` mode the whole order is one chunk. Bottom: in ``"lbl"`` mode each line's chunk (shaded) is the window the line covers over the velocity grid, and the windows of close lines overlap. No line's window reaches the hatched pixels at the ends of the order.

Fitting the CCF
---------------

The CCF of each chunk is fit once with a Gaussian plus a constant offset to determine the CCF's center and FWHM (:func:`~hispecdrp.primitives.utils.ccf.ccf_fitting.calc_ccf_metrics`). The fit is unweighted. It starts at the center of the velocity grid, and the center is bounded to within 20% of the grid's span of it. The FWHM starts at the mean :math:`\mathrm{FWHM}_\mathrm{obs} = \sqrt{\mathrm{FWHM}_\mathrm{eff}^2 + (v \sin i)^2}` of the chunk's lines, with :math:`\mathrm{FWHM}_\mathrm{eff}` from ``LINE_WIDTH``, and is bounded between 0.5 and 4 times it. When the mask has no ``LINE_WIDTH``, the FWHM is bounded between 1 km/s and 80% of the grid's span and starts in the middle of those bounds.

.. figure:: /_static/images/algorithms/stellar_rv_gaussian_fit.svg
   :width: 90%

RV and FWHM Errors from CCF
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The RV and FWHM errors of a chunk come from the Fisher information of its CCF, which gives the Cramér-Rao lower bound on each error, following the photon-noise limit of `Bouchy et al. (2001) <https://www.aanda.org/articles/aa/pdf/2001/29/aa1316.pdf>`_. The fitted model is

.. math::

   G(v) = A \exp\left(-4 \ln 2\, \frac{(v - v_0)^2}{w^2}\right) + c,

with amplitude :math:`A`, center :math:`v_0`, FWHM :math:`w` and offset :math:`c`. The Fisher information matrix :math:`\mathcal{I}` of these four parameters measures how strongly the CCF constrains each parameter and each pair of parameters. It has one row and one column per parameter, with elements

.. math::

   \mathcal{I}_{pq} = \sum_i \frac{(\partial G/\partial p)_i\, (\partial G/\partial q)_i}{N_\mathrm{sp}\, \sigma_{CCF,i}^2}, \qquad p, q \in \{A, v_0, w, c\}, \qquad N_\mathrm{sp} = \frac{\Delta v_\mathrm{pix}}{\Delta v_\mathrm{grid}},

summed over every point of the velocity grid. Here :math:`\sigma_{CCF,i}` is the CCF error (see `Interpolation`_), :math:`\Delta v_\mathrm{pix}` is the median pixel width of the chunk in velocity and :math:`\Delta v_\mathrm{grid}` is ``vel_step``. The factor :math:`N_\mathrm{sp}` is the number of CCF grid points per detector pixel. It accounts for the CCF points being correlated when the grid is finer than a pixel (:math:`N_\mathrm{sp} > 1`), and for each point standing for more than one pixel when the grid is coarser (:math:`N_\mathrm{sp} < 1`), so the errors don't depend on ``vel_step``. Like the KPF pipeline, the DRP doesn't limit :math:`N_\mathrm{sp}` to at least 1, which would make the errors grow with ``vel_step`` on grids coarser than a pixel.

The inverse :math:`\mathcal{I}^{-1}` is the covariance matrix of the parameters, so the RV and FWHM errors are the square roots of its :math:`(v_0, v_0)` and :math:`(w, w)` elements, the variances of :math:`v_0` and :math:`w`:

.. math::

   \sigma_\mathrm{RV} = \sqrt{(\mathcal{I}^{-1})_{v_0 v_0}}, \qquad \sigma_\mathrm{FWHM} = \sqrt{(\mathcal{I}^{-1})_{ww}}.

Inverting the full matrix includes the correlations of the RV and FWHM with the other parameters.

Combining the Chunks
--------------------

The RV of the exposure is the mean of the chunk RVs :math:`v_i`, weighted by each chunk's ``WEIGHT`` :math:`W_i`, which is the summed mask weight of the chunk's kept lines:

.. math::

   v = \frac{\sum_i W_i v_i}{\sum_i W_i}, \qquad \sigma_v = \frac{\sqrt{\sum_i W_i^2 \sigma_i^2}}{\sum_i W_i},

over the :math:`N` chunks with a finite RV and RV error and a positive weight. In ``"order"`` mode the chunks are the orders, and in ``"lbl"`` mode they are the individual lines.

With ``rv_outlier_sigma`` set, a chunk is also rejected when :math:`|v_i - \mathrm{median}(v)| > k \max(\mathrm{MAD}, \sigma_i)`, with :math:`k` = ``rv_outlier_sigma`` and MAD the median absolute deviation of the chunk RVs scaled to a standard deviation. The default is ``None`` and keeps all chunks. The chunks used have ``INLIER`` = 1.

Every combined value uses only the chunks with ``INLIER`` = 1, so no outlier enters any of them. The FWHM and BIS of the exposure and their errors are combined like the RV, from each chunk's ``FWHM`` and ``FWHM_ERR`` or ``BIS`` and ``BIS_ERR`` in place of :math:`v_i` and :math:`\sigma_i`. The BIS uses only the chunks whose ``BIS`` and ``BIS_ERR`` could be measured, so its :math:`N` can be smaller, and it is NaN when there are none. The CCF of the exposure is the mean of the chunk CCFs weighted by ``WEIGHT``.

CCF Metrics
-----------

The DRP will also compute several metrics from the CCF of each chunk and an average across chunks.

Bisector Inverse Slope
^^^^^^^^^^^^^^^^^^^^^^

The **line bisector** of a CCF is the midpoint of the CCF's two flanks at each level between its continuum and its minimum. The continuum is the mean of the CCF's first and last points. At 99 levels, from 1% to 99% of the depth, the blue and red flanks are found by linear interpolation outward from the minimum, and their mean velocity is the bisector.

The **bisector inverse slope** (BIS, Queloz et al. 2001) is

.. math::

   \mathrm{BIS} = v_\mathrm{shallow} - v_\mathrm{core},

where :math:`v_\mathrm{shallow}` is the mean bisector over 10-40% of the depth and :math:`v_\mathrm{core}` the mean over 55-90%. ``BIS_ERR`` is propagated from the CCF errors.

.. figure:: /_static/images/algorithms/stellar_rv_bisector.svg
   :width: 100%


Output Tables
-------------

The primitive writes two tables to the output L2 model for the star's fiber.

``RVCCF_FIB#`` has one row per chunk:

- **MBJDW**, **BERVW**: the ``MBJD`` and ``BERV`` (in m/s) of the fiber's ``BARYCORR_FIB#`` table, the same for every chunk.
- **RV**, **RV_ERR**: the chunk's RV and its error, in m/s.
- **WEIGHT**: the summed mask weight of the chunk's kept lines.
- **ORDER**: the echelle order of the chunk.
- **WAVEMIN**, **WAVEMAX**: the lowest and highest wavelengths of the chunk's pixels, in µm.
- **WAVECENTER**: the chunk's center in µm: the line's observed wavelength in ``"lbl"`` mode, and the middle of the order in ``"order"`` mode.
- **FWHM**, **FWHM_ERR**: the FWHM of the Gaussian fit to the chunk's CCF and its Cramér-Rao error, in m/s.
- **BIS**, **BIS_ERR**: the bisector inverse slope of the chunk's CCF and its error, in m/s.
- **INLIER**: 1 if the chunk was used in the combined RV, else 0.
- **CHUNK_ID**: the number of the chunk in the exposure, starting at 1.
- **N_GOOD**: the number of good pixels in the chunk.
- **VEL_MIN**, **VEL_MAX**, **VEL_STEP**: the first and last velocity of the CCF grid and its step, in m/s.
- **CCF**: the CCF of the chunk, which dips at the RV.

**To be implemented**:

The schema of the table also has ``RESOLUTION``, ``TELL_ABS``, ``RV_ABS`` and ``RV_ABS_ERR``, which the line-mask CCF doesn't fill yet.


``RVCCFAVG_FIB#`` has one row, with these values over the chunks used (see `Combining the Chunks`_):

- **MBJDW**, **BERVW**: the means of the chunks' ``MBJDW`` and ``BERVW``.
- **RV**, **RV_ERR**: the combined RV and its error, in m/s.
- **WAVECENTER**: the mean ``WAVECENTER`` of the chunks, in µm.
- **FWHM**, **FWHM_ERR**: the combined FWHM and its error, in m/s.
- **BIS**, **BIS_ERR**: the combined bisector inverse slope and its error, in m/s.
- **VEL_MIN**, **VEL_MAX**, **VEL_STEP**: the first and last velocity of the CCF grid and its step, in m/s.
- **CCF**: the mean of the chunks' CCFs, weighted by ``WEIGHT``.

**To be implemented**:

Its ``RESOLUTION``, ``TELL_ABS``, ``RV_ABS`` and ``RV_ABS_ERR`` are not computed yet and are NaN.



Documentation
-------------

The RVs are measured by :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`.

**The figures on this page are made by docs/scripts/make_stellar_rv_figures.py.**

References
----------

The HISPEC line mask generation and cross-correlation routines draw on the heritage of the KPF and SPIRou pipelines.

- KPF mask-line algorithm (``alg_rv_mask_line.py``): https://github.com/Keck-DataReductionPipelines/KPF-Pipeline/blob/81609b0ac0ab6d12536fb771bfdd0112001340c3/modules/radial_velocity/src/alg_rv_mask_line.py
- KPF masking algorithms (``alg.py``): https://github.com/Keck-DataReductionPipelines/KPF-Pipeline/blob/81609b0ac0ab6d12536fb771bfdd0112001340c3/modules/radial_velocity/src/alg.py
- KPF radial_velocity module: https://github.com/Keck-DataReductionPipelines/KPF-Pipeline/tree/81609b0ac0ab6d12536fb771bfdd0112001340c3/modules/radial_velocity/src
- spirou-ccf helper library (``spiroulib.py``): https://github.com/edermartioli/spirou-ccf/blob/main/spiroulib.py
- spirou-ccf example masks: https://github.com/edermartioli/spirou-ccf/tree/main/ccf_masks
- Bouchy et al. (2001), the photon-noise limit of RV measurements: https://www.aanda.org/articles/aa/pdf/2001/29/aa1316.pdf
