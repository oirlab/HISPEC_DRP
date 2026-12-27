==================
Stellar Line Masks
==================

A stellar line mask is a list of absorption lines, each with a center in microns, weight (typically the line depth), and other optional line dependent parameters. The stellar RV CCF (see :doc:`stellar_rvs_ccf`) uses a line mask to measure the RV of a star.

In Python, masks are represented by :class:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask` objects and saved as ``.mask.fits`` files. The HISPEC line mask generation and cross-correlation routines draw on the heritage of the KPF and SPIRou pipelines.

Making a Mask
-------------

A line mask is derived from a PHOENIX model with :func:`~hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template`. The PHOENIX template is chosen according to the nearest :math:`T_\mathrm{eff}` and :math:`\log g` based on stellar parameters from Gaia DR3 GSP-Phot, with solar metallicity and no alpha enhancement.  Without a Gaia :math:`\log g`, :math:`\log g = 4.5` is used. PHOENIX templates are saved in ``<HISPECDRP_CACHE>/phoenix/``, and line masks are saved in ``<HISPECDRP_CACHE>/line_masks/stars/``.

The method :func:`~hispecdrp.primitives.utils.ccf.line_masks.find_stellar_lines` finds the lines in the PHOENIX spectrum :math:`F(\lambda)` from 0.95 to 2.5 µm. The SED is left in, because the observed spectrum is not corrected for it. The steps are:

1. **Convolved template:** The template :math:`F` is convolved with a Gaussian kernel that approximately matches the instrumental resolution of HISPEC to create :math:`\tilde F`.

2. **Convolved line centers:** An initial set of absorption line centers :math:`\{\tilde\lambda_{0}\}` are identified in :math:`\tilde F` with the criteria :math:`\tilde F' = 0` and :math:`\tilde F'' > 0` based on a spline representation.

3. **Local continuum.** The maxima of :math:`\tilde F` are found with the criteria :math:`\tilde F' = 0` and :math:`\tilde F'' < 0`. Each minimum :math:`\tilde\lambda_{0}` of :math:`\tilde F` has its own local continuum :math:`\tilde F_c`. On each side, the continuum is taken at whichever comes first going out from :math:`\tilde\lambda_{0}`: the nearest maximum of :math:`\tilde F` that is still kept (see step 5) or ``max_continuum_distance`` (default 8 km/s). :math:`\tilde F_c` is the lower of the two sides.

   .. figure:: /_static/images/algorithms/line_mask_local_continuum.svg
      :width: 100%

4. **Prominence:** The prominence :math:`P` of a minimum :math:`\tilde\lambda_{0}` is its depth without the wing of a deeper line it may sit on, :math:`P = (F_\mathrm{top} - \tilde F(\tilde\lambda_{0}))/\tilde F_c`. On each side of :math:`\tilde\lambda_{0}`, the search runs past shallower minima and takes the highest maximum of :math:`\tilde F` before a deeper minimum (or the end of :math:`\tilde F`). :math:`F_\mathrm{top}` is the lower of those two maxima.

   .. figure:: /_static/images/algorithms/line_mask_prominence.svg
      :width: 100%

5. **Small ripples:** A minimum :math:`\tilde\lambda_{0}` whose prominence is below ``min_prominence`` (default 0.01) is considered only a small ripple, not a line, and is dropped. The two maxima on either side of it are replaced by the higher of the two. Dropping a ripple can change the continuum and prominence of the minima next to it, so steps 3 and 4 are repeated with the minima and maxima left, and ripples are dropped again until none are left. Each minimum keeps its continuum and prominence from this last pass, so small ripples on a line's wing don't stop the continuum search of step 3. Lines with large ripples on the wings can still be flagged by step 11 (asymmetry).

   .. figure:: /_static/images/algorithms/line_mask_small_ripple.svg
      :width: 100%

6. **Unconvolved line centers:** The absorption line centers :math:`\{\lambda_0\}` are identified in the unconvolved template :math:`F` with the criteria :math:`F' = 0` and :math:`F'' > 0` based on a spline representation.

7. **Unresolved lines:** A line center :math:`\lambda_0` is kept only if a convolved line center :math:`\tilde\lambda_{0}` left after step 5 is within ``max_match_distance`` (default 0.1 km/s) of it. This drops the lines that blend with a neighbor at the HISPEC resolution.

   .. figure:: /_static/images/algorithms/line_mask_blended_minima.svg
      :width: 100%

8. **Line continuum:** Each line center :math:`\lambda_0` has its own local continuum :math:`F_c`. On each side, the continuum is taken at whichever comes first going out from :math:`\lambda_0`: the nearest maximum of :math:`\tilde F` left after step 5 or ``max_continuum_distance``. :math:`F_c` is the lower of the two sides.

9. **Depth:** The line's depth is :math:`d = 1 - \tilde F(\lambda_0)/F_c`. It is the line's weight in the mask.

10. **Width:** The line width is its effective FWHM, :math:`\mathrm{FWHM}_\mathrm{eff} = c (\lambda_+ - \lambda_-)/\lambda_0` in km/s, where :math:`\lambda_-` and :math:`\lambda_+` are the first wavelengths on either side of :math:`\lambda_0` where :math:`\tilde F` rises to :math:`[\tilde F(\lambda_0) + F_c]/2`, halfway between the line center and the continuum. On each side, the search stops where that side's continuum was taken.

11. **Asymmetry:** The asymmetry :math:`A` measures how much the two sides of the line differ in :math:`\tilde F`. With :math:`f = \tilde F/F_c`, and :math:`f_\pm(\Delta\lambda) = f(\lambda_0 \pm \Delta\lambda)` the flux at a wavelength offset :math:`\Delta\lambda` on either side of :math:`\lambda_0`, the profile splits into a symmetric part :math:`f_\mathrm{sym} = (f_+ + f_-)/2` and an antisymmetric part :math:`f_\mathrm{asym} = (f_+ - f_-)/2`. :math:`\Delta\lambda_A` is the nearer of the two offsets, one on each side, where :math:`f` first rises to 1. The asymmetry is

    .. math::

       A = \frac{\int_0^{\Delta\lambda_A} |f_\mathrm{asym}(\Delta\lambda)| \, d\Delta\lambda}{\int_0^{\Delta\lambda_A} |1 - f_\mathrm{sym}(\Delta\lambda)| \, d\Delta\lambda}

    Out to :math:`\Delta\lambda_A`, both sides stay at or below the continuum, so :math:`A` ranges from 0 (perfectly symmetric line) up to 1.

    .. figure:: /_static/images/algorithms/line_mask_asymmetric_blend.svg
       :width: 100%

12. **Tilt:** The tilt :math:`T` measures how much :math:`\tilde F` slopes under the line. :func:`~hispecdrp.primitives.utils.ccf.line_masks.calc_line_tilt` fits a straight line by least squares to :math:`\tilde F` over the whole window :math:`\lambda_0 (1 \pm 1.5 \, \mathrm{FWHM}_\mathrm{eff}/c)`. With :math:`s` the fit's change in flux across the window, and :math:`\tilde F_-` and :math:`\tilde F_+` the flux at the window's two edges,

    .. math::

       T = \frac{|s|}{(\tilde F_- + \tilde F_+)/2 - \tilde F(\lambda_0)},

    the slope across the window relative to how far :math:`\tilde F(\lambda_0)` is below the edges' average. A symmetric line doesn't change the fit's slope, so :math:`T` measures only what slopes under the line, such as the wing of a neighbor, which the CCF's Gaussian fit can't follow. :math:`T` is infinite when :math:`\tilde F(\lambda_0)` isn't below the edges' average.

    .. figure:: /_static/images/algorithms/line_mask_tilted_line.svg
       :width: 100%

Every line left after step 7 is kept in the initial mask and saved to disk. To make the mask of any PHOENIX model:

.. code-block:: python

   from hispecdrp.primitives.utils.ccf.line_masks import make_line_mask_from_template

   params = {"teff": 3800, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}
   line_mask = make_line_mask_from_template(params)

The next section describes line mask files (``.mask.fits``) and the :class:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask` class.

Mask Files
----------

A :class:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask` is an astropy ``Table`` with one row per line. Its ``meta`` attribute is a ``dict`` that records how the mask was made.

Masks are saved as FITS files ending in ``.mask.fits`` (:meth:`LineMask.save <hispecdrp.primitives.utils.ccf.line_masks.LineMask.save>` and :meth:`LineMask.load <hispecdrp.primitives.utils.ccf.line_masks.LineMask.load>`). The mask metadata is stored in the primary HDU's header. The ``LINES`` extension holds the lines as a FITS table, with the same column names as the ``LineMask``:

.. list-table::
   :header-rows: 1

   * - Column
     - Contents
   * - ``CENTER``
     - The vacuum line center :math:`\lambda_0` in microns, a minimum of the unconvolved template :math:`F` (step 6).
   * - ``WEIGHT``
     - The line depth :math:`d = 1 - \tilde F(\lambda_0)/F_c` in :math:`\tilde F`, from step 9.
   * - ``PROMINENCE``
     - The line prominence :math:`P` in :math:`\tilde F`: as in step 4, of the kept minimum :math:`\tilde\lambda_{0}` nearest :math:`\lambda_0`, but divided by the line's :math:`F_c` from step 8.
   * - ``LINE_WIDTH``
     - The line's :math:`\mathrm{FWHM}_\mathrm{eff}` in km/s in :math:`\tilde F`, from step 10.
   * - ``ASYMMETRY``
     - The line asymmetry :math:`A` in :math:`\tilde F`. :math:`A=0` for a symmetric line, and at most 1.
   * - ``TILT``
     - The line tilt :math:`T` in :math:`\tilde F`. Infinite where it can't be measured.
   * - ``CONTINUUM``
     - The line's local continuum :math:`F_c` in :math:`\tilde F`, from step 8, in the unit of the PHOENIX flux. Only :func:`~hispecdrp.primitives.utils.ccf.line_masks.plot_line_mask` uses it.

Only ``CENTER`` and ``WEIGHT`` are required. The CCF skips each filtering step whose column is missing (see `Choosing the Lines`_). A mask is indexed like an astropy ``Table``, except that column names are case-insensitive, a column is also an attribute, and a single integer returns a dict with the uppercase names as its keys:

.. code-block:: python

   mask["CENTER"]    # The column of line centers (case insensitive)
   mask.center       # The same column (case insensitive)
   mask[0]           # A dict of the first line's values
   mask[[0, 5, 10]]  # A new LineMask with only those lines

The mask of a PHOENIX model is saved as ``<PHOENIX file stem>.mask.fits``, in ``<HISPECDRP_CACHE>/line_masks/stars/`` (:func:`~hispecdrp.primitives.utils.ccf.line_masks.get_line_mask_path`). :func:`~hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template` loads that file when it exists, unless its metadata indicates it was made from other PHOENIX parameters or it has no ``CONTINUUM`` column, in which case the mask is made again. The metadata also holds the PHOENIX file stem and parameters as ``phoenix_file``, ``phoenix_teff``, ``phoenix_logg``, ``phoenix_metallicity`` and ``phoenix_alpha``.

Choosing the Lines
------------------

A mask made from a PHOENIX model holds every line found in `Making a Mask`_, and many of them can't give a reliable RV. Before computing the CCF, the CCF primitive therefore filters the mask with :func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_lines`, and uses only the lines that pass. The filtering is done each time the primitive runs.

The lines are filtered in each order, with the cuts in the order below. Each cut is set by a parameter of :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`. A cut is skipped when the mask doesn't have the relevant column(s). A mask with only centers and weights gets only the separation cut, the depth cut and the cut on order edges and bad pixels. A line's observed wavelength is approximately :math:`\lambda_0 (1 + v_\mathrm{sys}/c)`.

1. **Prominence.** Lines with :math:`P <` ``mask_min_prominence`` (default 0.01) are dropped. This comes before the separation cut and the blend test, so small ripples on the wings of other lines don't count as neighbors. A PHOENIX mask made with the default ``min_prominence`` of 0.01 already has no such lines, so this cut matters only for a larger ``mask_min_prominence`` or a mask made another way. ``None`` or 0 turns this cut off.

2. **Separation.** When two neighboring lines are closer than ``mask_min_line_sep`` (in km/s, default 0), both are rejected, whatever their depths. ``None`` uses ``vel_half_window``, and 0 turns the cut off. This cut runs on every line that passes the prominence cut, so a line rejected by a later cut still rejects its neighbors.

3. **Blends.** Each line is broadened by :math:`v \sin i`, which is added in quadrature to its :math:`\mathrm{FWHM}_\mathrm{eff}` to give its observed :math:`\mathrm{FWHM}_\mathrm{obs}`. The broadening keeps the line's area, so its depth drops by the ratio :math:`\mathrm{FWHM}_\mathrm{eff} / \mathrm{FWHM}_\mathrm{obs}`. A neighbor within 30 km/s blends the line when, broadened the same way and modeled as a Gaussian, it absorbs more than ``mask_max_blend_ratio`` (default 0.1) of the line's broadened depth at the line's half maximum on the neighbor's side. The neighbor's absorption is set by its prominence rather than its depth, so a small line on the wing of a deep one doesn't count as deep. When the mask has no prominences, the depth is used. Two lines of similar depth that blend each other are both rejected. Like the separation cut, this test runs on every line that passes the prominence cut. ``None`` or ``np.inf`` turns the test off.

4. **Depth.** Lines with :math:`d <` ``mask_min_depth`` (default 0.02) are rejected. ``None`` or 0 turns this cut off.

5. **Asymmetry.** Lines with :math:`A >` ``mask_max_asymmetry`` (default 0.075) are rejected. These are typically several lines blended into one minimum. ``None`` or ``np.inf`` turns this cut off.

6. **Width.** Lines with :math:`\mathrm{FWHM}_\mathrm{eff} >` ``mask_max_line_width`` (default 5 km/s) are rejected. ``None`` or ``np.inf`` turns this cut off.

7. **Tilt.** Lines with :math:`T >` ``mask_max_tilt`` (default 0.5) are rejected. A line with a large tilt sits on the sloping wing of a neighbor. ``None`` or ``np.inf`` turns the cut off.

8. **Order edges and bad pixels.** In each order, a line is kept only if :math:`\lambda_0 (1 + v/c)` falls on the order's usable pixels for every

   .. math::

      v \in v_\mathrm{sys} \pm (31\,\mathrm{km/s} + \mathrm{vel\_half\_window} + v \sin i + \mathrm{vel\_step})

   The 31 km/s spans the largest possible barycentric corrections at Maunakea. The usable pixels are the order's good pixels, without the pixels at each end. A pixel with any DQ flag is bad. If a line has any bad pixels over the velocity range of the CCF, it is dropped from the CCF calculation.

Viewing Line Masks
------------------

:func:`~hispecdrp.primitives.utils.ccf.line_masks.plot_line_mask` plots a mask over its template as an interactive Plotly figure. The template is plotted in its own flux unit with no continuum divided out: as :math:`\tilde F` with ``convolved=True`` (the default), and as :math:`F` with ``convolved=False``. Each line is a stick from its ``CONTINUUM`` :math:`F_c` down to :math:`F_c (1 - d)`. :math:`d` and :math:`F_c` are measured in :math:`\tilde F`, so a stick ends at its line's center in :math:`\tilde F`, and is shorter than its line in :math:`F`. Hovering over the bottom of a stick shows the line's center and weight.

The mask can be a :class:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask` or the path of a ``.mask.fits`` file, filtered or not. The template can be arrays, with the wavelengths in microns, or the Quantities that :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_template` returns. The plot does no filtering of its own. Without ``filtered_mask``, every line is red. With ``filtered_mask``, a filtered copy of the mask, the lines in it are red and the others are gray. To see the lines that pass the prominence, separation, blend, depth, asymmetry and width cuts, filter the mask with :func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_blended_lines`:

.. code-block:: python

   from hispecdrp.primitives.utils.ccf.line_masks import filter_blended_lines, make_line_mask_from_template, plot_line_mask
   from hispecdrp.primitives.utils.phoenix import get_phoenix_template

   params = {"teff": 3800, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}
   wave, flux = get_phoenix_template(params)
   line_mask = make_line_mask_from_template(params)
   filtered_mask = filter_blended_lines(
       line_mask,
       vsini=0.0,
       max_blend_ratio=0.1,
       min_depth=0.02,
       max_asymmetry=0.075,
       max_line_width=5.0,
       min_prominence=0.01,
   )
   fig = plot_line_mask(line_mask, wave, flux, filtered_mask)
   fig.write_html("line_mask.html")


**The figures on this page are made by docs/scripts/make_stellar_rv_figures.py.**
