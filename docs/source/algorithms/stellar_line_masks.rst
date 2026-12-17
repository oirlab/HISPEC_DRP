==================
Stellar Line Masks
==================

A stellar line mask is a list of absorption lines, each with a vacuum center in microns and a weight. The stellar RV CCF (see :doc:`stellar_rvs_ccf`) uses it to find the RV of a star. The masks are :class:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask` objects, saved as ``.mask.fits`` files. The HISPEC line mask generation and cross-correlation routines draw on the heritage of the KPF and SPIRou pipelines.

.. figure:: /_static/images/algorithms/line_mask_flowchart.svg
   :width: 100%

   How a line mask is made and which of its lines the CCF uses in each order.

Making a Mask
-------------

A mask is made from the PHOENIX model nearest to the star's Gaia DR3 GSP-Phot Teff and logg, with solar metallicity and no alpha enhancement (:func:`~hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template`). Without a Gaia logg, logg 4.5 is used. The mask is saved next to the PHOENIX download and loaded from there the next time.

:func:`~hispecdrp.primitives.utils.ccf.line_masks.find_stellar_lines` finds the lines in the PHOENIX spectrum from 0.95 to 2.5 µm at its native resolution. It passes a cubic spline through the spectrum and looks between the spline's inflection points, where an absorption line bends the spectrum upward:

- A **line bottom** is a minimum of the spline. Its center is the minimum.
- A **line on a wing** bends another line's wing upward without making a minimum of its own. Its center is the point of largest curvature.

For each line the mask stores four values:

- **weight**: the line's depth, :math:`1 - F/F_c`, where the continuum :math:`F_c` is a polynomial in wavelength, of degree 6 by default, fit with ``np.polyfit`` to the whole spectrum from 0.95 to 2.5 µm, BSPEC and RSPEC together. Every line's depth is relative to this one continuum.
- **prominence**: the line's own depth, without the wing it may sit on.
- **asymmetry**: how much the two sides of a line bottom differ, out to 2 km/s from the bottom (see below). It is 0 for a symmetric line. A line on a wing has an asymmetry of 1.
- **center**: the vacuum wavelength of the line.

The asymmetry of a line bottom at :math:`\lambda_0` compares the flux on its red and blue sides at the same velocity :math:`v` from the bottom. With :math:`f = F/F_c` the flux divided by the continuum at the bottom, and :math:`f_\pm(v) = f(\lambda_0 (1 \pm v/c))` the flux on either side, the profile splits into a symmetric part :math:`f_\mathrm{sym} = (f_+ + f_-)/2` and an antisymmetric part :math:`f_\mathrm{asym} = (f_+ - f_-)/2`. The asymmetry is

.. math::

   A = \frac{\int_0^{2\,\mathrm{km/s}} |f_\mathrm{asym}(v)| \, dv}{\int_0^{2\,\mathrm{km/s}} |1 - f_\mathrm{sym}(v)| \, dv}

with both integrals taken with the trapezoid rule at 200 velocities. It is 0 for a symmetric line and at most 1 while the flux on both sides stays below the continuum.

The mask keeps every line, blended or not. Lines with a prominence below 0.01 are left out, because no CCF would use them.

.. figure:: /_static/images/algorithms/line_mask_example.svg
   :width: 100%

   A made-up spectrum with lines 1 km/s wide, and the mask that :func:`~hispecdrp.primitives.utils.ccf.line_masks.find_stellar_lines` finds in it. Each stick runs from the continuum down to the line's weight. With the default parameters below, the CCF uses the red lines and rejects the gray ones.

Mask Files
----------

A :class:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask` holds one value per line in each of four arrays, and a dict of metadata that records how the mask was made. Masks are saved as FITS files ending in ``.mask.fits`` (:meth:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask.save` and :meth:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask.load`). The primary HDU has no data, and its header holds the metadata. The ``LINES`` table holds the lines:

.. list-table::
   :header-rows: 1

   * - ``LineMask`` attribute
     - FITS
     - Contents
   * - ``centers``
     - ``CENTER`` column
     - The vacuum line centers in microns.
   * - ``weights``
     - ``WEIGHT`` column
     - The line depths, :math:`1 - F/F_c`.
   * - ``asymmetry``
     - ``ASYMMETRY`` column
     - The line asymmetries, 0 for a symmetric line.
   * - ``prominence``
     - ``PROMINENCE`` column
     - The line prominences, relative to a continuum of 1.
   * - ``metadata``
     - primary header
     - How the mask was made: the generator, the PHOENIX file, the wavelength range, the continuum degree and the line finder's settings.

A file without ``ASYMMETRY`` loads with an asymmetry of 0 for every line, and a file without ``PROMINENCE`` loads with each line's weight as its prominence. Indexing a mask with an integer returns a dict of that line's values, and indexing it with a slice, a boolean array or an array of indices returns a new mask with those lines.

The mask of a PHOENIX model is saved as ``<PHOENIX file stem>.mask.fits``, in the same folder as the PHOENIX spectrum (:func:`~hispecdrp.primitives.utils.ccf.line_masks.get_line_mask_path`). :func:`~hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template` loads that file when it exists, unless its metadata shows that it was made with other line finder settings, in which case the mask is made again.

Retrieving Line Masks
---------------------

:class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive` takes its mask from its ``mask`` parameter:

- ``None`` (the default): the PHOENIX mask for the target's Gaia Teff and logg (:meth:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive.get_target_line_mask`), made as described above. It raises an error when the target has no Gaia Teff.
- The path of a ``.mask.fits`` file, which is loaded with :meth:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask.load`.
- A :class:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask`. ``LineMask(centers, weights)`` makes a mask from a custom line list, with an asymmetry of 0 and each line's weight as its prominence.

Outside the primitive, :func:`~hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template` returns the mask of any PHOENIX model:

.. code-block:: python

   from hispecdrp.primitives.utils.ccf.line_masks import make_line_mask_from_template

   params = {"teff": 3800, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}
   line_mask = make_line_mask_from_template(params)

Choosing the Lines
------------------

Whether a line is blended depends on how broad the observed lines are, so the CCF picks the lines it uses each time it runs (:func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_lines`). These parameters of :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive` control which lines are used:

- ``mask_blend_separation`` (default 10 km/s) and ``vsini`` (default None, the Gaia ``vbroad``, or 0 when unset): A line is **blended** when another line within ``mask_blend_separation`` + 2 ``vsini`` has a prominence above ``mask_max_blend_ratio`` times the line's depth. Both lines of a blended pair of similar depth are rejected.
- ``mask_max_blend_ratio`` (default 0.1): the largest prominence of a neighbor, as a fraction of the line's depth, that still leaves the line unblended.
- ``mask_min_depth`` (default 0.02): **shallow** lines, with a depth below this, are rejected.
- ``mask_max_asymmetry`` (default 0.075): **asymmetric** lines, with an asymmetry above this, are rejected. These are several lines blended into one minimum, and lines on wings.
- ``rvsys`` (default None, the Gaia RV, or 0 when unset): In each order, a line is kept only if it stays on the order's usable pixels at every velocity within ``rvsys`` ± (31 km/s + the CCF half window + one velocity step). The usable pixels are the good pixels without the 8 pixels at each end of the order. The 31 km/s is the largest barycentric correction at Maunakea.
- ``mask_line_width`` (default ``"delta"``): a tophat line must stay on usable pixels across its whole width.

The blend test runs on the whole mask before the depth and asymmetry cuts, so a line that is too shallow or too asymmetric to be used still rejects its neighbors.

.. figure:: /_static/images/algorithms/line_mask_asymmetric_blend.svg
   :width: 100%

   Two lines 1.8 km/s apart blend into a single minimum, so the line finder finds only one line. Left: the red side of the minimum almost levels off. Right: folded about the minimum, the two sides differ. Their asymmetry, measured out to 2 km/s, is above ``mask_max_asymmetry``, so the line is rejected.

The ``rvsys`` range doesn't depend on the exposure's barycentric velocity, so every exposure of a star uses the same lines as long as its wavelength solution and bad pixels don't change.

Viewing Line Masks
------------------

:func:`~hispecdrp.primitives.utils.ccf.line_masks.plot_line_mask` plots a mask over its template as an interactive Plotly figure. The template is divided by the same polynomial continuum, fit from 0.95 to 2.5 µm, and each line is a stick from 1 down to 1 minus its weight. A line is red when :func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_blended_lines` keeps it with the given blend, depth and asymmetry settings, and gray when it is rejected. Hovering over the bottom of a stick shows the line's center and weight. The plot doesn't apply the usable-pixel cut, which depends on the observed orders.

.. code-block:: python

   import astropy.units as u

   from hispecdrp.primitives.utils.ccf.line_masks import make_line_mask_from_template, plot_line_mask
   from hispecdrp.primitives.utils.phoenix import get_phoenix_spectrum

   params = {"teff": 3800, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}
   wave, flux = get_phoenix_spectrum(params)
   fig = plot_line_mask(
       make_line_mask_from_template(params),
       wave.to_value(u.micron),
       flux.value,
       mask_blend_separation=10.0,
       mask_max_blend_ratio=0.1,
       mask_min_depth=0.02,
       mask_max_asymmetry=0.075,
   )
   fig.write_html("line_mask.html")

Documentation
-------------

Masks are made by :func:`~hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template`, saved and loaded by :class:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask`, filtered by :func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_lines` and plotted by :func:`~hispecdrp.primitives.utils.ccf.line_masks.plot_line_mask`. The figures on this page are made by ``docs/scripts/make_stellar_rv_figures.py``.
