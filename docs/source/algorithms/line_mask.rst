==========
Line masks
==========

This page documents the line masks used by ``line_mask``, the
:class:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask` class that holds them, and the unit
tests that validate them.


The ``LineMask`` class and the ``.mask.fits`` format
----------------------------------------------------

A line mask is a :class:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask`. It stores the vacuum
center of each line in microns (``centers``) and its weight (``weights``), both as numpy arrays.
The weight is the line's depth relative to a continuum of 1; it only matters relative to the other
lines. Indexing a mask with an integer returns a dict of that line's values, and indexing with a
slice, a boolean array or an array of indices returns a new mask with those lines.

Masks store no line widths. The line-mask CCF gives every line the width set by the
``mask_line_width`` parameter of
:class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`:

``mask_line_width="delta"``
   Each line is a **zero-width** line at its rest wavelength. In the mask CCF, each line
   contributes via interpolation of the spectrum onto the Doppler-shifted line center.

``mask_line_width=<width in km/s>``
   Each line is a **finite-width segment** of that full width, centered on the line. In the mask
   CCF, each segment contributes by evaluating the spectrum across the full shifted segment width
   (i.e. a segment-average statistic per trial velocity), rather than a single-point sample. The
   Lanczos and linear CCF average 8 points inside the segment; the spline CCF
   (``mask_interp="spline"``) integrates the spline exactly over the segment.

The spline CCF builds one cubic spline through all the usable pixels of each order (its good
pixels, without the 8 pixels at each end), and every line of the order reads that spline. A chunk
only picks which lines go into its CCF, not which pixels the CCF reads, so a line that
:func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_lines` keeps has a finite CCF at every velocity
of the grid.

An **optimized** mask also stores, for each line and each echelle order and fiber it was measured
in, the RV bias the DRP measured for that line (``rv_bias``, m/s), the same bias as a wavelength
shift (``wave_bias``, microns), the order (``orders``) and the fiber (``fibers``). It has one row per
line, order and fiber, so it can have more rows than the mask it was made from. The center stays the
original line center. When the CCF measures an order of a fiber, it uses only the rows of that
order and fiber, each at its center plus its wavelength bias
(:meth:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask.get_order_lines`).

Masks are saved as FITS files ending in ``.mask.fits``
(:meth:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask.save` /
:meth:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask.load`):

- The primary HDU has no data. Its header holds ``OPTIMIZED`` and the mask's ``metadata``, which
  records how the mask was made (for example the generator and its parameters).
- The ``LINES`` table holds ``CENTER`` (microns) and ``WEIGHT``, and for an optimized mask also
  ``RVBIAS`` (m/s), ``WAVEBIAS`` (microns), ``ORDER`` and ``FIBER``.

The bundled BT-Settl masks live under ``hispecdrp/data/ccf_masks/``; see the README there.

``StellarRVCCFPrimitive`` takes its mask from its ``mask`` parameter: the path of a ``.mask.fits``
file, or a ``LineMask``, such as ``LineMask(centers, weights)`` for a custom line list. With
``mask=None`` (the default),
:meth:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive.get_target_line_mask`
uses the intrinsic PHOENIX mask nearest to the target's Gaia DR3 Teff and logg
(``meta.target_gaia_teff`` and ``meta.target_gaia_logg``) at solar metallicity, and raises an error
when the target has no Gaia Teff.


PHOENIX masks (``line_masks``)
------------------------------

:mod:`hispecdrp.primitives.utils.ccf.line_masks` builds two masks per PHOENIX model and caches them next
to the PHOENIX download:

- The **intrinsic** mask (:func:`~hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template`)
  holds every line that :func:`~hispecdrp.primitives.utils.ccf.line_masks.find_stellar_lines` finds in
  the PHOENIX spectrum at its native resolution, blended or not, weighted by depth. The lines are
  found on a cubic spline of the spectrum: the line bottoms (minima), and the lines on another
  line's wing, which only make a shoulder. An isolated line curves the spectrum upward only around
  its bottom, so a stretch of upward curvature between two inflection points with no minimum in it
  is a line on a wing. Such a line is centered where the curvature is largest, and its depth
  includes the wing it sits on, so the blend test rejects the line whose wing it is on. Bottoms
  shallower than 0.001, and wing lines whose curvature is that of a Gaussian line shallower than
  0.001 with a 1 km/s sigma, are numerical noise and are left out. A single line is symmetric
  about its bottom, so each bottom gets an asymmetry (``ASYMMETRY`` column) from its
  continuum-normalized flux :math:`f` on either side. At a distance :math:`x` from the bottom
  :math:`\lambda_0`, the profile splits into a symmetric part
  :math:`f_\mathrm{sym}(x) = [f(\lambda_0 + x) + f(\lambda_0 - x)] / 2` and an antisymmetric part
  :math:`f_\mathrm{asym}(x) = [f(\lambda_0 + x) - f(\lambda_0 - x)] / 2`, and the asymmetry is

  .. math::

     A = \frac{\int_0^L |f_\mathrm{asym}(x)| \, dx}{\int_0^L |1 - f_\mathrm{sym}(x)| \, dx}

  with :math:`L` = 2 km/s. It is 0 for a symmetric line and at most 1 while the flux on both sides
  stays below the continuum. A bottom with a large asymmetry is several lines blended into one
  minimum. Wing lines get an asymmetry of 1.
- The **ccfopt** mask
  (:func:`~hispecdrp.primitives.utils.ccf.line_masks.make_ccfopt_line_mask`) is an optimized
  mask. Each unblended line of the intrinsic mask is measured alone in each order of fiber 1 on a
  spectrum simulated at zero velocity, and
  :func:`~hispecdrp.primitives.utils.ccf.line_masks.correct_line_mask_rvbias` records the measured RV
  of each line and order as its bias. The mask is measured and corrected twice. In the first pass,
  a line is dropped from an order when the FWHM of its CCF there, from a Gaussian plus a constant
  fitted to it, is more than ``max_fwhm`` MAD standard deviations (1.4826 times the MAD; 3 by
  default) above the median FWHM of the lines of the same spectrograph. The masks are saved as ``<PHOENIX stem>.L1.ccfopt.mask.fits`` and
  ``<PHOENIX stem>.L0.ccfopt.mask.fits``, for line RVs measured from L1 and from L0 spectra.

Whether a line is blended depends on how broad the lines are in the observed spectrum, so the CCF
rejects blended, shallow and asymmetric lines, not the mask. The CCF picks the lines of each order
with :func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_lines`, which calls
:func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_blended_lines` and then
:func:`~hispecdrp.primitives.utils.ccf.line_masks.drop_lines_off_usable_pixels` (the order-edge and
bad-pixel cut, described in :doc:`stellar_rv`), and returns the lines of each order.
:func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_blended_lines` rejects a line when another
mask line within ``mask_blend_separation + 2 vsini`` (km/s) is deeper than ``mask_max_blend_ratio``
times its depth, and then drops the lines shallower than ``mask_min_depth`` and those with an
asymmetry above ``mask_max_asymmetry``. ``vsini`` is 0 by default; ``None`` uses the target's Gaia
``vbroad``. All lines count as neighbors in the blend test. These are parameters of
:class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`. By default
the blend test and depth cut reject nothing, because the bundled BT-Settl masks have weights
normalized to sum to 1 rather than depths. The asymmetry cut is 0.01 by default; masks without
asymmetries, such as the BT-Settl masks, give every line 0. ``make_ccfopt_line_mask``
takes the same four parameters to measure the lines of the ccfopt mask, by default a
10 km/s separation, a ratio of 0.1, a minimum depth of 0.1 and a maximum asymmetry of 0.01, and a
CCF that uses the mask should be given the same values.

:func:`~hispecdrp.primitives.utils.ccf.line_masks.plot_line_mask` plots a mask over its template,
divided by its continuum, as an interactive Plotly figure. It draws each line as a stick down to
its depth, red when ``filter_blended_lines`` keeps it with the given CCF settings and gray when it
rejects it:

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
       mask_min_depth=0.1,
       mask_max_asymmetry=0.01,
   )
   fig.write_html("line_mask.html")

To see the mask lines on an observed spectrum instead, run
:class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive` with
``save_overlay_debug=True``. It writes a ``*_mask_overlay_debug_fib<N>.html`` page that shows, for
each chunk, the spectrum with the mask lines the CCF used, shifted to a velocity you can change, next
to the chunk's CCF.


Unit tests
----------

``tests/stage2/test_line_masks.py`` validates the ``LineMask`` class and the PHOENIX mask code:

- ``test_line_mask_save_load_and_index`` saves and loads an optimized mask, indexes one row, and
  checks the lines the CCF uses in one order.
- ``test_correct_line_mask_rvbias`` checks both passes of the RV bias correction of a ccfopt mask.
- ``test_drop_broad_lines`` checks that the FWHM cut of the ccfopt mask drops only the line whose
  CCF is much broader than the others.
- ``test_find_stellar_lines`` checks the line finder on a synthetic spectrum, including a line on
  another line's wing that has no minimum of its own, and the asymmetry of the bottom it makes
  asymmetric.
- ``test_filter_blended_lines`` checks the blend test, depth cut and asymmetry cut the CCF applies.
- ``test_filter_lines`` checks that a line is dropped when it reaches an order's edge pixels or a
  bad pixel within the systemic RV plus or minus 31 km/s and the CCF half window, or when it is
  blended within the blend distance widened by twice the Gaia vsini.
- ``test_restrict_mask_to_chunk`` checks that a chunk's CCF gets only the lines that can land in
  the chunk at some velocity of the grid.
- ``test_plot_line_mask`` checks that the plot normalizes the template and splits the kept and
  rejected lines.
