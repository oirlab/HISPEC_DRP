==========
Line masks
==========

This page documents the line masks used by ``line_mask``, the
:class:`~hispecdrp.primitives.utils.line_masks.LineMask` class that holds them, the utilities in
:mod:`hispecdrp.utils.line_mask_utils`, and the unit tests that validate them.


The ``LineMask`` class and the ``.mask.fits`` format
----------------------------------------------------

A line mask is a :class:`~hispecdrp.primitives.utils.line_masks.LineMask`. It stores the vacuum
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

An **optimized** mask also stores, for each line and each echelle order and fiber it was measured
in, the RV bias the DRP measured for that line (``rv_bias``, m/s), the same bias as a wavelength
shift (``wave_bias``, microns), the order (``orders``) and the fiber (``fibers``). It has one row per
line, order and fiber, so it can have more rows than the mask it was made from. The center stays the
original line center. When the CCF measures an order of a fiber, it uses only the rows of that
order and fiber, each at its center plus its wavelength bias
(:meth:`~hispecdrp.primitives.utils.line_masks.LineMask.get_order_lines`).

Masks are saved as FITS files ending in ``.mask.fits``
(:meth:`~hispecdrp.primitives.utils.line_masks.LineMask.save` /
:meth:`~hispecdrp.primitives.utils.line_masks.LineMask.load`):

- The primary HDU has no data. Its header holds ``OPTIMIZED`` and the mask's ``metadata``, which
  records how the mask was made (for example the generator and its parameters).
- The ``LINES`` table holds ``CENTER`` (microns) and ``WEIGHT``, and for an optimized mask also
  ``RVBIAS`` (m/s), ``WAVEBIAS`` (microns), ``ORDER`` and ``FIBER``.

The bundled BT-Settl masks live under ``hispecdrp/data/ccf_masks/``.

``StellarRVCCFPrimitive`` takes its mask from its ``mask`` parameter: the path of a ``.mask.fits``
file, or a ``LineMask``, such as ``LineMask(centers, weights)`` for a custom line list. With
``mask=None`` (the default),
:meth:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive.get_target_line_mask`
uses the intrinsic PHOENIX mask nearest to the target's Gaia DR3 Teff and logg
(``meta.target_gaia_teff`` and ``meta.target_gaia_logg``) at solar metallicity, and raises an error
when the target has no Gaia Teff.


PHOENIX masks (``line_masks``)
------------------------------

:mod:`hispecdrp.primitives.utils.line_masks` builds two masks per PHOENIX model and caches them next
to the PHOENIX download:

- The **intrinsic** mask (:func:`~hispecdrp.primitives.utils.line_masks.make_line_mask_from_template`)
  holds every line that :func:`~hispecdrp.primitives.utils.line_masks.find_stellar_lines` finds in
  the PHOENIX spectrum at its native resolution, blended or not, weighted by depth. The lines are
  found on a cubic spline of the spectrum: the line bottoms (minima), and the lines on another
  line's wing, which only make a shoulder. An isolated line curves the spectrum upward only around
  its bottom, so a stretch of upward curvature between two inflection points with no minimum in it
  is a line on a wing. Such a line is centered where the curvature is largest, and its depth
  includes the wing it sits on, so the blend test rejects the line whose wing it is on. Bottoms
  shallower than 0.001, and wing lines whose curvature is that of a Gaussian line shallower than
  0.001 with a 1 km/s sigma, are numerical noise and are left out. A single line is symmetric
  about its bottom, so each bottom gets an asymmetry (``ASYMMETRY`` column) from its left and right
  slopes at the same distance from it: the largest absolute value of
  (|slope left| - |slope right|) / (|slope left| + |slope right|) at 0.25 to 2 km/s in 0.25 km/s
  steps, from 0 for a symmetric line to 1. A bottom with a large asymmetry is several lines blended
  into one minimum. Wing lines get an asymmetry of 1.
- The **rvbias-corrected** mask
  (:func:`~hispecdrp.primitives.utils.line_masks.make_rvbias_corrected_line_mask`) is an optimized
  mask. Each unblended line of the intrinsic mask is measured alone in each order of fiber 1 on a
  spectrum simulated at zero velocity, and
  :func:`~hispecdrp.primitives.utils.line_masks.correct_line_mask_rvbias` records the measured RV
  of each line and order as its bias. The mask is measured and corrected twice.

Whether a line is blended depends on how broad the lines are in the observed spectrum, so the CCF
rejects blended, shallow and asymmetric lines, not the mask.
:func:`~hispecdrp.primitives.utils.line_masks.filter_blended_lines` rejects a line when another
mask line within ``mask_blend_separation`` (km/s) is deeper than ``mask_max_blend_ratio`` times its
depth, and then drops the lines shallower than ``mask_min_depth`` and those with an asymmetry above
``mask_max_asymmetry``. All lines count as neighbors in the blend test. These are parameters of
:class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`. By default
the blend test and depth cut reject nothing, because the bundled BT-Settl masks have weights
normalized to sum to 1 rather than depths. The asymmetry cut is 0.1 by default; masks without
asymmetries, such as the BT-Settl masks, give every line 0. ``make_rvbias_corrected_line_mask``
takes the same four parameters to measure the lines of the rvbias-corrected mask, by default a
10 km/s separation, a ratio of 0.1, a minimum depth of 0.1 and a maximum asymmetry of 0.1, and a
CCF that uses the mask should be given the same values.

:func:`~hispecdrp.primitives.utils.line_masks.plot_line_mask` plots a mask over its template,
divided by its continuum, as an interactive Plotly figure. It draws each line as a stick down to
its depth, red when ``filter_blended_lines`` keeps it with the given CCF settings and gray when it
rejects it:

.. code-block:: python

   import astropy.units as u

   from hispecdrp.primitives.utils.line_masks import make_line_mask_from_template, plot_line_mask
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
       mask_max_asymmetry=0.1,
   )
   fig.write_html("line_mask.html")

To see the mask lines on an observed spectrum instead, run
:class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive` with
``save_overlay_debug=True``. It writes a ``*_mask_overlay_debug_fib<N>.html`` page that shows, for
each chunk, the spectrum with the mask lines the CCF used, shifted to a velocity you can change, next
to the chunk's CCF.


Line-mask utilities (``line_mask_utils``)
-----------------------------------------

:mod:`hispecdrp.utils.line_mask_utils` provides packaged-mask paths, chunk restriction and the
BT-Settl template-to-mask tooling used by ``line_mask``.

- **Template mask generation**: loads a stellar template (HDF5 via
  :mod:`hispecdrp.utils.spectral_template_utils`), detects absorption centers (e.g.
  :func:`~hispecdrp.utils.line_mask_utils.detect_template_line_centers_gradient_um`),
  applies depth/deblending/telluric filters, and writes a mask via
  :func:`~hispecdrp.utils.line_mask_utils.build_line_mask_from_template` (weights sum to 1). The
  generation parameters are saved in the mask's metadata. The builders return the output path
  and the :class:`~hispecdrp.primitives.utils.line_masks.LineMask`.

- **CCF integration**: :func:`~hispecdrp.utils.line_mask_utils.restrict_mask_to_chunk` keeps the
  lines that can fall in one chunk.

See ``hispecdrp/data/ccf_masks/README.md`` and ``hispecdrp/data/atmosphere/README.md`` for bundled-mask
and transmission-file notes.


Unit tests
----------

``tests/stage2/test_line_masks.py`` validates the ``LineMask`` class and the PHOENIX mask code:

- ``test_line_mask_save_load_and_index`` saves and loads an optimized mask, indexes one row, and
  checks the lines the CCF uses in one order.
- ``test_correct_line_mask_rvbias`` checks both passes of the rvbias correction.
- ``test_find_stellar_lines`` checks the line finder on a synthetic spectrum, including a line on
  another line's wing that has no minimum of its own, and the asymmetry of the bottom it makes
  asymmetric.
- ``test_filter_blended_lines`` checks the blend test, depth cut and asymmetry cut the CCF applies.
- ``test_plot_line_mask`` checks that the plot normalizes the template and splits the kept and
  rejected lines.

The unit tests in ``tests/stage2/test_line_mask_utils.py`` validate small mathematical helpers and
the template-built masks. Highlights:

- **Bundled data access (optional)**

  - ``test_load_mktrans_bundled`` and ``test_mean_transmission_interval`` validate atmospheric
    transmission file loading and a simple velocity-interval mean.
  - ``test_fit_half_width_k2_all_matches_default_constant`` reads the old bundled
    ``*.tophat.mas`` masks when present and skips otherwise.

- **Line-center detection math and helpers**

  - ``test_parabolic_depth_uses_flux_continuum_ratio_not_interp_of_depth`` ensures refined depth is
    computed as \(1 - F(\lambda)/F_c(\lambda)\) with interpolated \(F\) and \(F_c\), not by
    interpolating the ratio-derived depth grid.
  - ``test_continuum_normalized_d2_matches_parabolic_curvature`` validates the curvature estimator
    for a known parabolic profile.
  - ``test_cluster_max_depth_prefers_deeper`` validates clustering behavior by keeping the deepest
    line in a blended group.
  - ``test_local_min_continuum_normalized_flux_um_window`` validates the local-min window logic.
  - ``test_segment_mean_depth_averages_over_interval`` and
    ``test_segment_mean_depth_empty_interval_is_nan`` validate segment averaging behavior.

- **Masks**

  - ``test_restrict_mask_to_chunk`` validates chunk restriction.
  - ``test_build_line_mask_from_template`` validates the output name, weight normalization and the
    saved file of template-built masks.
