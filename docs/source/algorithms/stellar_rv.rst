===========================
Stellar RV primitive (L2)
===========================

The HISPEC DRP supports two cross-correlation based stellar radial-velocity (RV) algorithms
dispatched by :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`:

``template``
   Cross-correlate an observed spectrum against a (rest-frame) **template spectrum** in
   :math:`\ln\lambda` and fit the CCF peak to estimate RV.

``line_mask``
   Cross-correlate an observed spectrum against a **line mask** (a weighted list of line
   locations, optionally with finite widths), producing a mask statistic as a function of trial
   velocity and fitting its peak to estimate RV.

For line-mask **file formats**, the :class:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask` class, and
template-to-mask **generation**, see :doc:`line_mask`.

For **shared CCF machinery** (template and mask-line paths, peak fitting, and deriving RV from a CCF
curve in :mod:`~hispecdrp.primitives.utils.ccf.ccf_utils`), see :doc:`ccf`.


Primitive overview and references
---------------------------------

At a high level, :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`:

- reads ``SPEC_FIB*``, ``SPEC_ERR_FIB*``, ``SPEC_DQ_FIB*``, and ``WAVE_FIB*`` from the input L2 model,
- runs the selected algorithm per fiber and (optionally) a subset of echelle orders,
- writes ``RVCCF_FIB*`` / ``RVCCFAVG_FIB*`` (and optional CCF supplement columns) on the output L2 clone, and
- optionally writes/opens Plotly previews and overlay-debug HTML via
  :mod:`hispecdrp.primitives.stellar_rv.previews.stellar_rv_preview`.

The ``line_mask`` implementation is inspired by public mask-line CCF descriptions and open code
in the community; HISPEC DRP does not ship Keck KPF pipeline source.

References
^^^^^^^^^^

* KPF mask-line algorithm reference (``alg_rv_mask_line.py``):
  https://github.com/Keck-DataReductionPipelines/KPF-Pipeline/blob/81609b0ac0ab6d12536fb771bfdd0112001340c3/modules/radial_velocity/src/alg_rv_mask_line.py
* KPF radial_velocity module source tree:
  https://github.com/Keck-DataReductionPipelines/KPF-Pipeline/tree/81609b0ac0ab6d12536fb771bfdd0112001340c3/modules/radial_velocity/src
* spirou-ccf helper library (``spiroulib.py``):
  https://github.com/edermartioli/spirou-ccf/blob/main/spiroulib.py
* spirou-ccf example masks:
  https://github.com/edermartioli/spirou-ccf/tree/main/ccf_masks


Units and conventions
---------------------

- **Velocities**: internally, RVs and CCF velocity axes are in **m/s** across both algorithms.
  Some preview surfaces may *display* km/s for readability (labels/hover text), but stored values
  and primitive inputs/outputs remain m/s unless explicitly documented otherwise.

- **Wavelengths**: wavelength arrays and chunk centers are in **micron** (µm).

- **Chunks**: ``chunk_width_vel`` sets how each order is cut into chunks that each give one RV.
  ``"LBL"`` (the default) or ``0`` gives each mask line its own chunk, ``"order"`` makes each
  echelle order one chunk, and any other number is the largest chunk width in **km/s**.

- **Center and barycentric velocities**: ``ccf_input_velocity`` (m/s) falls back to the Gaia RV in
  ``meta.target_gaia_rvsys`` when unset and to 0 m/s when that is also missing, and ``vel_bc`` (m/s) falls back to
  ``meta.target_barycentric_velocity``, which the barycentric correction primitive writes.

- **Tables**: outputs are written to ``RVCCF_FIB*`` (per-chunk) and ``RVCCFAVG_FIB*`` (fiber summary).
  Column units follow the table schema (typically RV in m/s and wavelength in µm).


RV tables and data storage (RVCCF)
----------------------------------

L2 datamodel formatting (code references)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The RV tables are defined as L2 datamodel extensions in
:mod:`hispecdrp.datamodels.extensions`. The helper
:func:`~hispecdrp.datamodels.extensions.create_rv_extensions` maps these HDU schemas to the
fiber-specific HDU names (e.g. ``RVCCF_FIB1``).

The canonical column definitions are the module-level dictionaries:

- :data:`~hispecdrp.datamodels.extensions.RVCCF_HDU`
- :data:`~hispecdrp.datamodels.extensions.RVCCFAVG_HDU`

The stellar RV primitive writes two main product tables per fiber:

``RVCCF_FIB*``
   Per-chunk measurements. Each row corresponds to a wavelength chunk (or line-window segment
   when line-by-line chunking is used). The table includes:

   - ``RV`` / ``RV_ERR``: per-chunk RV estimate and uncertainty (m/s)
   - ``ORDER``: echelle order number
   - ``WAVELENGTH``: chunk center wavelength (µm)
   - ``INLIER``: robust inlier mask used for aggregation
   - optional CCF supplement columns (velocity axis metadata and CCF arrays) when enabled

``RVCCFAVG_FIB*``
   Aggregate RV and uncertainty for the fiber. For the line-mask CCF, the RV is the mean of the
   line RVs weighted by their mask weights, which are the same at every RV and signal-to-noise
   (the RV errors are not used as weights), after the optional MAD rejection set by
   ``rv_outlier_sigma``. The reported uncertainty is the larger of the propagated error of that
   weighted mean and ``MAD/√N``. The template CCF combines its chunks with MAD rejection and an
   inverse-variance weighted mean, with the uncertainty
   :math:`\\max(\\sigma_{\\mathrm{IVW}},\\,\\mathrm{MAD}/\\sqrt{N})`.

For details of the combination logic, see
:func:`~hispecdrp.primitives.stellar_rv.rv_combine_utils.combine_rv_estimates_median_mad_weighted`.

Preview plots
-------------

The pipeline provides two preview surfaces:

Unified Plotly preview
   The standard stellar-RV preview (RV vs wavelength, CCF + Gaussian fits, residuals) is produced
   by :func:`~hispecdrp.primitives.stellar_rv.previews.stellar_rv_preview.create_stellar_rv_preview`.

Overlay debug HTML
   Interactive spectrum + CCF overlay HTML for debugging mask-line (and template) behavior. For
   ``line_mask``, the spectrum panel shows the observed spectrum with shifted mask segments,
   and a dense Lagrange-interpolated spectrum trace using the same interpolation order as the mask
   CCF.

The overlay debug page is written by
:func:`~hispecdrp.primitives.stellar_rv.previews.stellar_rv_preview.write_mask_overlay_debug_pages`.


Workflow outline (``line_mask``)
--------------------------------

This is a high-level outline of what :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`
does when ``algorithm="line_mask"`` for one fiber (the template-CCF algorithm follows a different path).

#. **Entry point**

   :meth:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive._run_algorithm_line_mask`
   gets the center velocity
   (:meth:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive.get_ccf_input_velocity`)
   and the barycentric velocity
   (:meth:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive.get_barycentric_velocity`),
   then calls the fiber driver:

   - :func:`~hispecdrp.primitives.utils.ccf.ccf_utils.run_ccf_line_mask_for_fiber`

#. **Velocity axis**

   The fiber driver builds one **uniform** velocity grid with
   :func:`~hispecdrp.primitives.utils.ccf.ccf_utils._make_velocity_grid`. It runs from the center
   velocity minus ``vel_half_window`` to the center velocity plus ``vel_half_window`` in steps of
   ``vel_step``. With ``chunk_width_vel="LBL"`` the half window is at least five steps. The template
   algorithm uses the same grid
   (:meth:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive.get_velocity_grid`).

#. **Per-order chunking and mask CCF**

   For each echelle order in ``do_orders``, the driver computes wavelength chunks from ``chunk_width_vel``:

   - equal-wavelength chunks via :func:`~hispecdrp.primitives.utils.ccf.ccf_utils.get_order_chunk_count`
     (``"order"`` or a width in km/s), or
   - line-by-line Voronoi chunks for ``"LBL"``, cut down to a 15 km/s band about each line, which need
     a center velocity
     (see :func:`~hispecdrp.primitives.utils.ccf.ccf_utils.build_line_mask_chunk_wavelength_intervals_line_by_line`).
     A line whose band doesn't fit inside the order's usable pixels (below) is dropped.

   Before any order is measured,
   :func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_lines` picks the lines each order uses.
   It rejects the blended, shallow and asymmetric lines with
   :func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_blended_lines`, with the blend distance
   widened by ``2 vsini``. Then, in each order,
   :func:`~hispecdrp.primitives.utils.ccf.line_masks.drop_lines_off_usable_pixels` drops every line
   that, with its full width, touches an unusable pixel at any observed velocity within ``rvsys``
   plus or minus ``MAX_BERV_M_S`` (31 km/s, the largest barycentric velocity at Maunakea) and the
   CCF half window. One pixel is enough. The usable pixels are the order's good pixels (finite
   wavelength, flux and error, a positive error, no ``DO_NOT_USE`` flag), leaving out the
   ``ORDER_EDGE_PIXELS`` (8) pixels at each end: the blaze calibration rolls off over the first and
   last few pixels, so the blaze-corrected flux there is too high. A line that runs off the order
   somewhere on the grid would add to the CCF at some velocities and not at others, which puts a
   step in the CCF.

   That velocity range doesn't depend on the exposure's barycentric velocity or on the center of
   its CCF grid, so every exposure of a star uses the same lines, as long as its wavelength
   solution and bad pixels don't change. A line used in some exposures and not in others would
   move the weighted mean RV by its own bias. The per-order workers below still drop the lines
   that leave the order over their own grid
   (:func:`~hispecdrp.primitives.utils.ccf.ccf_utils.drop_order_edge_lines`), which only drops a
   line when the grid is centered more than 31 km/s from ``rvsys``.

   The per-order worker calls:

   - :func:`~hispecdrp.primitives.utils.ccf.ccf_utils.rv_per_chunks_line_mask`

   which runs the Numba kernel over all chunks (parallel ``prange`` over chunk index when applicable):

   - :func:`~hispecdrp.primitives.utils.ccf.ccf_utils._calc_mask_ccf_chunks_numba`

   producing per-chunk arrays ``CCF(v)`` and (when requested) ``ccf_err(v)``.

#. **Per-chunk RV and uncertainty**

   Per-chunk RVs come from a Gaussian fit to the (stored-convention) CCF:

   - Line-mask path: :func:`~hispecdrp.primitives.utils.ccf.ccf_utils.fit_ccf_rv`
     via :func:`~hispecdrp.primitives.utils.ccf.ccf_utils.rv_per_chunks_line_mask`
     (Numba Lanczos-3 or linear sampler; ``mask_interp`` / ``max_cores``)
   - Legacy / template helpers: :func:`~hispecdrp.primitives.utils.ccf.ccf_utils.fit_ccf_rv`

   The reported chunk ``RV`` / ``RV_ERR`` are the Gaussian centroid and its
   photon-weighted Gaussian uncertainty (interpolated science-pixel errors,
   oversampling-corrected). Fiberflat / blaze terms in ``SPEC_ERR`` are not
   used as independent CCF-bin noise. Per-chunk ``RV_ERR`` decreases with S/N
   and converges to a numerical floor in the noiseless limit.
   A discrete-peak Numba seed may be used only when the Gaussian fit does not succeed.

   **CCF sign convention:** stored CCF rows (RVCCF / preview slots) follow the negated convention
   so the absorption-like feature appears as a **peak** near the true RV (see
   :data:`~hispecdrp.primitives.utils.ccf.ccf_utils.LINE_MASK_CCF_STORED_NEGATED_FROM_RAW`).

#. **Fiber-level aggregation**

   For the line-mask CCF, the line RVs are combined into a fiber RV as the mean weighted by each
   line's mask weight (the summed weight of the mask lines in a chunk), so a line has the same
   weight at every RV and signal-to-noise, and the median is never substituted for the mean. The
   template CCF combines its chunks with
   :func:`~hispecdrp.primitives.stellar_rv.rv_combine_utils.combine_rv_estimates_median_mad_weighted`
   (inverse-variance weights). In both, the MAD rejection threshold is ``rv_outlier_sigma``, and
   ``None`` or ``np.inf`` turns the rejection off; the obsolete ``chunk_rv_max_abs_m_s`` and
   ``chunk_rv_prior_half_width_m_s`` gates are no longer applied.

#. **Previews and RVCCF supplement**

   When previews are requested, the driver builds preview slots and runs per-slot Gaussian/refine:

   - :func:`~hispecdrp.primitives.utils.ccf.ccf_utils.finalize_ccf_preview_dict`


Additional notes (primitive behavior and details)
-------------------------------------------------

- **Default CCF step**: ``vel_step`` defaults to **50 m/s**. Very long velocity grids may be subsampled inside
  :func:`~hispecdrp.primitives.utils.ccf.ccf_utils.fit_ccf_rv` to keep fitting robust and fast.

- **Overlay debug HTML chunking and gating**: the mask/template overlay debug pages list wavelength
  chunks (matching ``chunk_width_vel`` chunking, or line-by-line Voronoi bins for
  ``chunk_width_vel="LBL"``) and gate chunk inclusion with ``ccf_min_good_pixels`` and
  data quality flags (e.g. ``DO_NOT_USE``), consistent with the underlying chunk drivers.

- **Overlay embedded array downsampling (display-only)**: for the **overlay debug preview HTML**
  only, embedded arrays (spectrum / CCF / template traces) are downsampled before being written into
  the page to keep file sizes reasonable. This affects **what is plotted in the browser**, not the
  underlying pipeline arrays or RVCCF products. Limits are controlled by the environment variables
  ``HISPECDRP_MASK_OVERLAY_SPECTRUM_MAX_POINTS``,
  ``HISPECDRP_MASK_OVERLAY_CCF_MAX_POINTS``, and ``HISPECDRP_TEMPLATE_OVERLAY_MAX_TEMPLATE_POINTS``
  (see :mod:`~hispecdrp.primitives.stellar_rv.previews.stellar_rv_preview`).

- **Dense interpolated spectrum trace in overlay debug HTML**: the overlay debug page always
  includes a dense interpolated spectrum trace using the same interpolation as the mask CCF
  (``mask_interp``). See “Preview plots” above for the dense grid formula.

- **Overlay initial velocity**: the overlay page’s initial velocity matches the center velocity
  (``ccf_input_velocity`` or the Gaia RV) when known; otherwise it defaults to ``0`` m/s.


Unit tests and command-line overrides
-------------------------------------

The main integration tests for stellar RV live in ``tests/stage2/test_stellar_rv_primitive.py``.

Useful command-line / environment overrides used by these tests include:

``HISPECDRP_SHOW_BSPEC_BTSETTL_PREVIEWS=1``
   Single switch for optional stellar-RV previews in ``tests/stage2/test_stellar_rv_primitive.py``: after BT-Settl BSPEC
   integration tests, write and open preview HTML (mask-overlay + unified Plotly for ``line_mask``,
   and unified Plotly + template-overlay HTML for ``template`` when that optional leg runs).
   Also enables the unified Plotly preview in ``test_stellar_rv_primitive_recovers_rv_per_chunk``. Forces
   HTML-only behavior for the unified Plotly preview (skips Kaleido PNG export when this env is set;
   see :mod:`hispecdrp.primitives.stellar_rv.previews.stellar_rv_preview`). When unset, those optional
   preview legs are skipped.

``HISPECDRP_BSPEC_BTSETTL_ORDER``
   Which BSPEC echelle orders the BT-Settl BSPEC tests use. **Default** when unset is ``139``
   (single order). Set to ``all`` to use every BSPEC order from ``HISPECConfig``. Otherwise a
   comma-separated list of integer echelle orders (e.g. ``139,140``).

``HISPECDRP_BSPEC_BTSETTL_CHUNK_WIDTH_VEL=<float or order>``
   Override the chunk width (km/s, or ``order``) used in the BT-Settl BSPEC tests.

``HISPECDRP_BSPEC_BTSETTL_RELAX_PARALLEL_ASSERTS=1``
   Relax strict RV recovery / benchmark assertions for exploratory runs (previews still run).


See also
--------

- :mod:`hispecdrp.primitives.utils.ccf.ccf_utils` — template CCF + mask-line CCF
- :mod:`hispecdrp.primitives.utils.lanczos` — Lanczos interpolation and Doppler paint
- :mod:`hispecdrp.utils.spectral_template_utils`
- :mod:`hispecdrp.primitives.stellar_rv.previews.stellar_rv_preview` — preview generation


API references
--------------

.. autoclass:: hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive
   :members:
   :undoc-members:
   :no-index:

