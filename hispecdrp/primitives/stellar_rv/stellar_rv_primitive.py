"""Stellar radial-velocity primitive (template and mask-line CCF).

Algorithm overview and references live in ``docs/source/algorithms/stellar_rvs_ccf.rst``.
"""

import logging

import astropy.table
import numpy as np

from ... import datamodels
from ..base_primitive import BasePrimitive
from ..utils.ccf.ccf_utils import run_ccf_line_mask_for_fiber
from ..utils.ccf.line_masks import LineMask, filter_lines, make_line_mask_from_template
from ..utils.ccf.rv_combine_utils import calc_weighted_mean, combine_rvs_median_mad
from ..utils.spectral_utils import get_fiber_spectrum
from .stellar_rv_preview import create_stellar_rv_preview


__all__ = [
    "StellarRVCCFPrimitive",
    "get_target_line_mask",
]

logger = logging.getLogger(__name__)


class StellarRVCCFPrimitive(BasePrimitive):
    """
    Cross-correlate L2 spectra against a template or a line mask to measure RV.

    **Algorithms**

    * ``line_mask`` (default) — mask-shifted CCF using a **line mask**
      (:class:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask`, by default the PHOENIX mask for
      the target's Gaia Teff and logg). Each line
      is a delta function or a tophat of ``mask_line_width``, and the spectrum is interpolated
      onto it as ``mask_interp`` says (default a cubic spline).
    * ``template`` — weighted CCF in :math:`\\ln\\lambda` against a stellar
      template; per-chunk RVs; median/MAD rejection; inverse-variance mean
      (:mod:`~hispecdrp.primitives.utils.ccf.ccf_utils`).

    All constructor arguments list their **default** from :attr:`PARAMETERS`; override per run as
    needed. Order matches the grouped layout in :attr:`PARAMETERS`.

    Parameters
    ----------
    suffix : str
        **Default:** ``"stellar_rv"``. Short label used by the framework for this primitive’s
        derived products, logging, and file naming together with ``output_dir``.
    method : str
        **Default:** ``"line_mask"``. ``"line_mask"`` runs :meth:`run_algorithm_line_mask` (the
        line-mask CCF) and ``"template"`` runs :meth:`run_algorithm_template` (the log-λ template
        CCF, not implemented yet).
    do_fibers : sequence of str or None
        **Default:** ``None``. The fiber with the starlight, as a one-element list (e.g. ``["1"]``);
        only one fiber is supported. ``None`` uses the fiber whose ``meta.object_fiber<N>`` is
        ``"SCIENCE"``. See :meth:`get_do_traces`.
    do_orders : sequence of int or None
        **Default:** ``None``. Echelle **order numbers** (not row indices) to include. ``None``
        selects all orders handled by the same L2 helper as sibling primitives (subject to
        config / model).
    template_path : str or None
        **Default:** ``None``. Path to a stellar template spectrum on disk for
        ``template``.
    template_wavelength : array-like or None
        **Default:** ``None``. In-memory template wavelength grid (µm). Used with
        ``template_flux`` when you do not load from ``template_path``.
    template_flux : array-like or None
        **Default:** ``None``. Template flux samples matching ``template_wavelength`` (same length).
    mask : str, LineMask or None
        **Default:** ``None``. The line mask for ``line_mask``: the path of a ``.mask.fits`` file
        or a :class:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask`. A mask made from a custom
        line list in memory is ``LineMask({"CENTER": centers, "WEIGHT": weights})``, optionally
        with the columns ``LINE_WIDTH`` (each line's FWHM in km/s), ``ASYMMETRY`` and
        ``PROMINENCE``. The mean observed FWHM of each chunk's lines, each line's ``LINE_WIDTH``
        and ``vsini`` added in quadrature, bounds the FWHM of its Gaussian fit between 0.5 and 4
        times that width; without ``LINE_WIDTH``, the FWHM is bounded between
        1 km/s and 80% of the velocity grid's span. The cuts below that need a column the mask
        doesn't have are skipped. ``None`` uses the intrinsic PHOENIX
        mask for the target's Gaia Teff and logg, from :meth:`get_target_line_mask`.
    mask_line_width : str or float
        **Default:** ``"delta"``. **Mask algorithm only:** the width given to every mask line.
        ``"delta"`` (or ``0``) makes each line a delta
        function, read at its Doppler-shifted center. A number is the full width in km/s of a
        tophat centered on each line, over which the interpolated spectrum is averaged.
    mask_interp : str
        **Default:** ``"spline"``. **Mask algorithm only:** how the spectrum is interpolated
        between pixels. ``"lanczos"`` uses Lanczos-3 and ``"linear"`` uses linear interpolation,
        both in :func:`~hispecdrp.primitives.utils.ccf.ccf_utils._calc_mask_ccf_chunks_numba`.
        ``"spline"`` uses one cubic spline through the usable pixels of each order
        (:func:`~hispecdrp.primitives.utils.ccf.ccf_spline.compute_ccf_spline`). With all
        three, a tophat line takes the mean of the interpolated spectrum over it, from the exact
        integral of the interpolant. With
        all three, the RV of each chunk comes from one Gaussian fit to its CCF with
        :func:`~hispecdrp.primitives.utils.ccf.ccf_fitting.calc_ccf_metrics`.
    mask_min_prominence : float or None
        **Default:** ``0.01``. **Mask algorithm only:** the smallest prominence of a mask line that is
        used. It is applied before the blend test, so a small ripple on another line's wing doesn't
        count as a neighbor. ``None`` or ``0`` turns the cut off, and it is skipped for a mask without
        prominences. A PHOENIX mask made by
        :func:`~hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template` with its
        default ``min_prominence`` of 0.01 has no less prominent lines, so the cut matters only
        above 0.01 or for a mask made another way.
    mask_min_line_sep : float or None
        **Default:** ``0.0``. **Mask algorithm only:** the smallest distance in km/s from a mask
        line to its nearest neighbor for which the line is used. Both lines of a closer pair are
        rejected, whatever their depths. ``None`` uses ``vel_half_window``, and ``0`` turns the cut
        off. It is applied after the prominence cut, so a small ripple doesn't count as a neighbor,
        and before the other cuts, so a neighbor that can't be used itself still rejects a line.
    mask_max_blend_ratio : float or None
        **Default:** ``0.1``. **Mask algorithm only:** the blend test. Each mask line is modeled as
        a Gaussian of its FWHM in the mask, which a PHOENIX mask measures at the HISPEC resolution,
        broadened by ``vsini`` in quadrature. A line is rejected when a neighbor's
        modeled absorption at the line's near half maximum is more than this fraction of the line's
        observed depth (see :func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_blended_lines`).
        The CCF picks the lines it uses in each order with
        :func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_lines`, which applies this blend
        test, the depth, asymmetry, line width and tilt cuts below, and the order-edge and bad-pixel
        cut described under ``rvsys``. ``None`` or ``np.inf`` turns the blend test off, and it is skipped for a mask without widths. Masks from
        :mod:`~hispecdrp.primitives.utils.ccf.line_masks` keep every line, blended or not, so set
        this and ``mask_min_depth`` for them.
    mask_min_depth : float or None
        **Default:** ``0.02``. **Mask algorithm only:** the smallest weight of a mask line that is
        used. It is applied after the blend test, so a line too shallow to be used still rejects
        its neighbors. ``None`` or ``0`` turns the cut off.
    mask_max_asymmetry : float or None
        **Default:** ``0.075``. **Mask algorithm only:** the largest asymmetry of a mask line that is
        used, 0 for a symmetric line. The asymmetry is stored in PHOENIX masks from
        :func:`~hispecdrp.primitives.utils.ccf.line_masks.find_stellar_lines`, measured in the
        PHOENIX spectrum convolved with a Gaussian of the median Zemax resolution of the line's
        order: a line whose two sides differ is several lines blended into one minimum, or sits on
        a neighbor's wing.
        The cut is skipped for a mask without asymmetries. It is applied after the blend test, so an
        asymmetric line still rejects its neighbors. ``None`` or ``np.inf`` turns the cut off.
    mask_max_line_width : float or None
        **Default:** ``5.0``. **Mask algorithm only:** the largest FWHM in km/s of a mask line that
        is used. The FWHM is stored in PHOENIX masks from
        :func:`~hispecdrp.primitives.utils.ccf.line_masks.find_stellar_lines`, measured in the
        PHOENIX spectrum convolved with a Gaussian of the median Zemax resolution of the line's
        order. ``None`` or ``np.inf`` turns the cut off, and it is
        skipped for a mask without widths. It is applied after the blend test, so a wide line still
        rejects its neighbors.
    mask_max_tilt : float or None
        **Default:** ``0.5``. **Mask algorithm only:** the largest tilt of a mask line that is
        used. The tilt is stored in PHOENIX masks from
        :func:`~hispecdrp.primitives.utils.ccf.line_masks.find_stellar_lines`, measured in the
        PHOENIX spectrum convolved with a Gaussian of the median Zemax resolution of the line's
        order, without ``vsini``: the change across the window of a straight line fit by least
        squares to the flux over 1.5 times the line's FWHM in that spectrum on either side of it,
        relative to how far the flux at the line's center is below the average of the window's
        edges (:func:`~hispecdrp.primitives.utils.ccf.line_masks.calc_line_tilt`). The cut is
        skipped for a mask without ``TILT``. ``None`` or ``np.inf`` turns the cut off.
    vsini : float or None
        **Default:** ``None``. The projected rotation velocity of the star in km/s. It is added in
        quadrature to each line's FWHM, as a Gaussian of FWHM ``vsini``, in the blend test and in
        the FWHM bounds of the CCF's Gaussian fits, and it widens the half width of the CCF
        velocity grid by ``vsini``.
        ``None`` uses the target's Gaia ``vbroad``, ``meta.target_gaia_vbroad``, or 0 when that
        isn't set.
    rvsys : float or None
        **Default:** ``None``. **Mask algorithm only:** the systemic RV of the star in km/s. Each
        order uses only the lines that stay on its usable pixels (its good pixels, without
        ``ORDER_EDGE_PIXELS`` at each end) at every observed velocity within ``rvsys`` plus or minus
        :data:`~hispecdrp.primitives.utils.ccf.line_masks.MAX_BERV_M_S` (31 km/s),
        ``vel_half_window``, ``vsini`` and ``vel_step``. The range doesn't depend on the exposure, so every exposure of a star uses the same
        lines. ``None`` uses the target's Gaia RV, ``meta.target_gaia_rvsys``, or 0 when that isn't
        set.
    chunk_mode : str or None
        **Default:** ``"order"``. How each order is cut into **chunks** that each give one RV. The
        strings are case-insensitive.
        ``"order"`` or None makes each echelle order one chunk.
        ``"lbl"`` (line by line) gives every mask line its own chunk, which holds only that line
        and the pixels of the band it covers over the CCF grid, its predicted λ at the grid center
        plus or minus the grid's half width; see
        :func:`~hispecdrp.primitives.utils.ccf.ccf_utils.rv_per_chunks_line_mask`.
        It needs a center velocity (``ccf_input_velocity`` or the Gaia RV) and the ``line_mask``
        algorithm; the ``template`` algorithm uses ``"order"`` in its place.
    rv_outlier_sigma : float or None
        **Default:** ``None``. Multiplier for error-aware chunk rejection before the
        weighted mean of :meth:`combine_chunk_rvs`: keep chunks with
        ``|RV − center| <= rv_outlier_sigma * max(MAD, σ_i)`` (see
        :func:`~hispecdrp.primitives.utils.ccf.rv_combine_utils.combine_rvs_median_mad`).
        ``None`` rejects none.
    vel_step : float
        **Default:** ``40.0``. The step (m/s) of the CCF velocity grid.
    ccf_input_velocity : float or None
        **Default:** ``None``. The center velocity (m/s) of the CCF velocity grid, which runs from
        center − (``vel_half_window`` + vsini) to center + (``vel_half_window`` + vsini) in steps
        of ``vel_step``. ``None`` uses the Gaia RV of the input model, ``meta.target_gaia_rvsys``
        (stored in km/s), or 0 when that isn't set. See :meth:`get_initial_velocity`.
    vel_half_window : float
        **Default:** ``10.0``. The half width (km/s) of the CCF velocity grid about the center
        velocity, before ``vsini`` is added (see :meth:`get_vel_half_window`).
    vel_bc : float or None
        **Default:** ``None``. **Both algorithms:** the barycentric velocity (m/s). ``None`` uses
        ``meta.target_barycentric_velocity`` of the input model, which
        :class:`~hispecdrp.primitives.barycenter_correction.barycorr_primitive.BarycenterCorrectionPrimitive`
        or the simulators write, or 0 when that is unset. It enters the CCF as
        :math:`\\lambda_{\\rm obs} = \\lambda_{\\rm rest}(1+v/c)/(1+v_{\\rm bc}/c)` for ``line_mask``, and
        as the same shift in :math:`\\ln\\lambda` for ``template``. See :meth:`get_barycentric_velocity`.
    output_model : str
        **Default:** ``"L2Model"``. Datamodel type name passed to
        :meth:`~hispecdrp.primitives.base_primitive.BasePrimitive.get_output_model` when cloning
        the input to attach RVCCF tables.
    max_cores : int or None
        **Default:** ``None``. Upper bound on parallel **Numba** threads: template path uses it for
        echelle-order parallelism; mask path passes it to
        :func:`~hispecdrp.primitives.utils.ccf.ccf_utils.run_ccf_line_mask_for_fiber` / chunk loops.
        ``None`` lets :func:`~hispecdrp.utils.parallelization_utils.resolve_numba_threads` pick a
        host-appropriate count; ``1`` forces single-threaded, reproducible runs.
    """

    PARAMETERS = {
        # --- Dispatch ---
        "suffix": "stellar_rv",
        "method": "line_mask",  # "line_mask" or "template"
        "do_fibers": None,
        "do_orders": None,
        # --- Stellar template (template): template_* ---
        "template_path": None,
        "template_wavelength": None,
        "template_flux": None,
        # --- Mask line list & mask-only analysis (line_mask): mask_* ---
        "mask": None,  # path or LineMask; None -> PHOENIX mask for the Gaia Teff and logg
        "mask_line_width": "delta",  # "delta" or a tophat full width in km/s
        "mask_interp": "spline",  # "lanczos" (Lanczos-3), "linear" or "spline"
        "mask_min_prominence": 0.01,  # None or 0 -> no prominence cut
        "mask_min_line_sep": 0.0,  # km/s; None -> vel_half_window, 0 -> no separation cut
        "mask_max_blend_ratio": 0.1,  # None or np.inf -> no blend test
        "mask_min_depth": 0.02,  # None or 0 -> no depth cut
        "mask_max_asymmetry": 0.075,  # None or np.inf -> no asymmetry cut
        "mask_max_line_width": 5.0,  # FWHM in km/s; None or np.inf -> no line width cut
        "mask_max_tilt": 0.5,  # None or np.inf -> no tilt cut
        "vsini": None,  # km/s; None -> meta.target_gaia_vbroad (0 if unset)
        "rvsys": None,  # km/s; None -> meta.target_gaia_rvsys (0 if unset)
        # --- Shared chunking & chunk RV aggregation (both algorithms) ---
        "chunk_mode": "order",  # "order" or None (one chunk per order), or "lbl" (one chunk per line)
        "rv_outlier_sigma": None,  # None -> no outlier rejection
        # --- CCF velocity grid & shared CCF analysis (both algorithms) ---
        "vel_step": 40.0,  # m/s; step of the CCF velocity grid
        "ccf_input_velocity": None,  # m/s; None -> meta.target_gaia_rvsys, else 0
        "vel_half_window": 10.0,  # km/s; half width of the CCF velocity grid, before vsini is added
        "vel_bc": None,  # m/s; None -> meta.target_barycentric_velocity
        # --- Output & compute ---
        "output_model": "L2Model",
        "max_cores": None,
    }

    def _perform(self):
        """
        Run stellar RV on the input model(s) and produce L2 output.

        For template mode, loads the stellar template, then for each input model and
        each fiber runs CCF (debug Python or Numba-parallel), combines chunk RVs, and writes
        RVCCF_FIB# and RVCCFAVG_FIB# tables to the output L2 model.

        Returns
        -------
        dict
            With key "output" containing the output L2 model (or list of models).
        """

        # Open input model
        input_model = datamodels.open(self.dataset)

        # Initialize output model
        output_model = self.get_output_model(
            input_model,
            output_model=self.output_model,
            include_data=True,
        )

        # Which fibers and orders to process
        do_fibers, do_orders = self.get_do_traces(
            input_model,
            do_fibers=self.do_fibers,
            do_orders=self.do_orders,
        )

        # Starlight can only fall on one fiber
        if do_fibers is None:
            logger.warning("No fiber to process: Skipping primitive.")
            self.run = False
            return dict(output=output_model)
        star_fiber = do_fibers[0]
        logger.info(
            f"Starlight on fiber {star_fiber}",
        )

        if len(do_orders) == 0:
            logger.warning("No orders to process")
            self.run = False
            return dict(output=output_model)

        # Run the desired algorithm
        method = self.method.lower()
        if method == "template":
            # Load the template
            template_wave, template_flux = self.get_stellar_template(output_model)

            # Run the algorithm, outputs stored in output_model
            self.run_algorithm_template(
                output_model,
                template_wave,
                template_flux,
                star_fiber,
                do_orders,
            )

        elif method == "line_mask":
            # Load the line mask and keep the lines each order uses
            lines_by_order = self.get_line_mask(output_model, star_fiber, do_orders)

            # Run the algorithm and store the per-chunk table on the output model
            rvccf_table = self.run_algorithm_line_mask(
                output_model,
                lines_by_order,
                star_fiber,
                do_orders,
            )
            setattr(output_model, f"rvccf_fib{star_fiber}", rvccf_table)

        else:
            raise ValueError(f"Unknown method {self.method}")

        # Combine RVs
        self.combine_chunk_rvs(output_model, star_fiber)

        return dict(output=output_model)

    @staticmethod
    def get_do_traces(
        input_model: datamodels.L2Model,
        do_fibers: list | None = None,
        do_orders: list[int] | None = None,
    ) -> tuple[list | None, list[int]]:
        """
        Returns the fiber with the starlight, as a one-element list, and the echelle orders to process.

        The fiber is ``do_fibers`` when that is given, and otherwise the fiber whose
        ``meta.object_fiber<N>`` is ``"SCIENCE"`` (:func:`get_star_fiber`). Only one fiber is
        supported. The fibers are None when ``do_fibers`` is None and no fiber is marked
        ``"SCIENCE"``. The orders are ``do_orders`` when that is given, and otherwise all the orders
        of ``input_model``.

        Raises
        ------
        ValueError
            If ``do_fibers`` holds more than one fiber.
        """
        if do_fibers is None:
            star_fiber = get_star_fiber(input_model)
            do_fibers = None if star_fiber is None else [star_fiber]
        elif len(do_fibers) != 1:
            raise ValueError(
                f"StellarRVCCFPrimitive supports only one fiber, got do_fibers={do_fibers!r}.",
            )

        if do_orders is None:
            do_orders = input_model.orders

        return do_fibers, do_orders

    def get_stellar_template(
        self,
        *args,
        **kwargs,
    ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError("Not implemented yet")
        # return template_wave, template_flux

    def get_line_mask(
        self,
        model: datamodels.L2Model,
        fiber: int | str | None = None,
        orders: list[int] | None = None,
        split_orders: bool = True,
    ) -> dict[int, LineMask] | LineMask:
        """
        Returns the line mask for the ``line_mask`` algorithm, either split into the lines each order uses or whole.

        The mask is ``self.mask`` when that is a ``LineMask``, the mask loaded from that path when it
        is a path, and otherwise the PHOENIX mask nearest to the target's Gaia Teff and logg from
        :func:`get_target_line_mask`, which is created and cached in ``HISPECDRP_CACHE`` the first
        time it is needed.

        With ``split_orders`` True, the mask is passed through
        :func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_lines`, which applies the prominence, separation, blend, depth, asymmetry, line width and tilt
        cuts (``mask_min_prominence``, ``mask_min_line_sep``, ``mask_max_blend_ratio``, ``mask_min_depth``,
        ``mask_max_asymmetry``, ``mask_max_line_width``, ``mask_max_tilt`` and ``vsini``) and keeps
        in each order only the lines that stay on its usable pixels around ``rvsys``.

        Parameters
        ----------
        model : datamodels.L2Model
            The input spectrum. Its Gaia metadata picks the PHOENIX mask when ``mask`` is None, and
            its wavelengths and bad pixels decide which lines each order keeps.
        fiber : int or str, optional
            The fiber whose orders the lines are filtered for. It is needed when ``split_orders`` is True.
        orders : list of int, optional
            The echelle orders to filter the lines for. It is needed when ``split_orders`` is True.
        split_orders : bool, optional
            Whether to return the filtered lines of each order (True, the default) or the whole mask
            without any cuts (False).

        Returns
        -------
        dict of int to LineMask, or LineMask
            The lines each order in ``orders`` uses when ``split_orders`` is True, and the whole
            line mask when it is False.
        """
        if isinstance(self.mask, LineMask):
            line_mask = self.mask
        elif isinstance(self.mask, str):
            line_mask = LineMask.load(self.mask)
        elif self.mask is None:
            line_mask = get_target_line_mask(model)
        else:
            raise ValueError(
                "mask must be a LineMask or a path to a mask file, or None to use the PHOENIX mask.",
            )

        if not split_orders:
            return line_mask

        # filter_lines takes every velocity in m/s
        vsini = self.get_vsini(model)
        rvsys = self.get_rvsys(model)

        # Line width
        line_width = self.get_line_width()

        # The last point of a centered velocity grid can pass its half window by up to half a
        # step, so the lines are kept on usable pixels over one more step.
        vel_half_window = self.get_vel_half_window(model)

        # The separation cut, which is vel_half_window when it is unset
        min_line_sep = self.mask_min_line_sep
        if min_line_sep is None:
            min_line_sep = self.vel_half_window

        return filter_lines(
            line_mask,
            model,
            fiber,
            orders,
            vel_half_window=vel_half_window + self.vel_step,
            line_width=line_width,
            max_blend_ratio=self.mask_max_blend_ratio,
            min_depth=self.mask_min_depth,
            max_asymmetry=self.mask_max_asymmetry,
            max_tilt=self.mask_max_tilt,
            max_line_width=self.mask_max_line_width,
            min_prominence=self.mask_min_prominence,
            min_line_sep=1000.0 * min_line_sep,
            vsini=vsini,
            rvsys=rvsys,
        )

    def get_line_width(self) -> float:
        """
        Returns the full width in m/s of every mask line, which is 0 for delta lines.

        ``mask_line_width`` is ``"delta"`` or a width in km/s, so ``"delta"`` returns 0 and a
        number is converted from km/s to m/s.
        """
        if self.mask_line_width == "delta":
            return 0.0
        return 1000.0 * self.mask_line_width

    def get_chunk_mode(self) -> str:
        """
        Returns how each order is cut into chunks: ``"lbl"`` or ``"order"``.

        ``chunk_mode`` of None means ``"order"``, and the strings are case-insensitive.

        Raises
        ------
        ValueError
            If ``chunk_mode`` is not ``"lbl"``, ``"order"`` or None.
        """
        if self.chunk_mode is None:
            return "order"
        chunk_mode = self.chunk_mode.lower()
        if chunk_mode not in ("lbl", "order"):
            raise ValueError(f"chunk_mode must be 'lbl', 'order' or None, got {self.chunk_mode!r}.")
        return chunk_mode

    def get_vsini(self, model) -> float:
        """
        Returns the projected rotation velocity of the star in m/s.

        It is ``vsini`` (km/s) when that is set. Otherwise it is the Gaia ``vbroad`` of the target,
        ``model.meta.target_gaia_vbroad`` (km/s), or 0 when that isn't set.
        """
        if self.vsini is not None:
            return 1000.0 * self.vsini
        vbroad_gaia = getattr(model.meta, "target_gaia_vbroad", None)
        if vbroad_gaia is not None and np.isfinite(vbroad_gaia):
            return 1000.0 * vbroad_gaia
        return 0.0

    def get_rvsys(self, model) -> float:
        """
        Returns the systemic RV of the star in m/s.

        It is ``rvsys`` (km/s) when that is set. Otherwise it is the Gaia RV of the target,
        ``model.meta.target_gaia_rvsys`` (km/s), or 0 when that isn't set.
        """
        if self.rvsys is not None:
            return 1000.0 * self.rvsys
        rv_gaia = getattr(model.meta, "target_gaia_rvsys", None)
        if rv_gaia is not None and np.isfinite(rv_gaia):
            return 1000.0 * rv_gaia
        return 0.0

    def get_initial_velocity(self, model) -> float:
        """
        Returns the center velocity (m/s) of the CCF velocity grid for ``model``.

        It is ``ccf_input_velocity`` when that is set. Otherwise it is the Gaia RV of the target,
        ``model.meta.target_gaia_rvsys``, converted from km/s to m/s, or 0 when that isn't set.
        """
        if self.ccf_input_velocity is not None:
            return self.ccf_input_velocity
        rv_gaia = getattr(model.meta, "target_gaia_rvsys", None)
        if rv_gaia is not None and np.isfinite(rv_gaia):
            return rv_gaia * 1000.0
        return 0.0

    def get_vel_half_window(self, model) -> float:
        """
        Returns the half width (m/s) of the CCF velocity grid for ``model``.

        It is ``vel_half_window``, converted from km/s, plus the star's projected rotation
        velocity from :meth:`get_vsini`, so the grid covers the wings of a rotationally broadened
        CCF.
        """
        return 1000.0 * self.vel_half_window + self.get_vsini(model)

    def get_velocity_grid(self, model) -> np.ndarray:
        """
        Returns the velocity grid (m/s) of the CCF for ``model``.

        The grid runs from the center velocity (:meth:`get_initial_velocity`) minus the half
        width from :meth:`get_vel_half_window` to the center plus that half width, in steps of
        ``vel_step``.
        """
        center = self.get_initial_velocity(model)
        vel_half_window = self.get_vel_half_window(model)
        # The half step makes the grid include center + vel_half_window when the window is a whole number of steps
        return np.arange(
            center - vel_half_window,
            center + vel_half_window + 0.5 * self.vel_step,
            self.vel_step,
        )

    def get_barycentric_velocity(self, model) -> float:
        """
        Returns the barycentric velocity (m/s) that the CCF uses for ``model``.

        It is ``vel_bc`` when that is set, and otherwise ``model.meta.target_barycentric_velocity``,
        which :class:`~hispecdrp.primitives.barycenter_correction.barycorr_primitive.BarycenterCorrectionPrimitive`
        or the simulators write, or 0 when that is unset.
        """
        if self.vel_bc is not None:
            return self.vel_bc
        vel_bc = getattr(model.meta, "target_barycentric_velocity", None)
        if vel_bc is None or not np.isfinite(vel_bc):
            return 0.0
        return vel_bc

    def run_algorithm_line_mask(
        self,
        model: datamodels.L2Model,
        lines_by_order: dict[int, LineMask],
        fiber: str,
        do_orders: list[int],
    ) -> astropy.table.Table:
        """
        Runs the line-mask CCF on each chunk of one fiber and returns the per-chunk RVs and CCFs.

        Parameters
        ----------
        model : datamodels.L2Model
            The input model to compute the CCF for.
        lines_by_order : dict of int to LineMask
            The lines each order uses, from :meth:`get_line_mask`.
        fiber : str
            The fiber index to process (e.g. "1", "2", "3").
        do_orders : list[int]
            The echelle order numbers to include in the CCF computation.

        Returns
        -------
        astropy.table.Table
            The ``RVCCF_FIB*`` table of the fiber, with one row per chunk. Every chunk's MBJDW and
            BERVW (m/s) are the MBJD and BERV of the fiber's ``barycorr_fib*`` table.
        """

        # The spectrum of each order
        spectrum = get_fiber_spectrum(model, fiber, do_orders)

        # Velocity grid and barycentric velocity in m/s
        vel_grid = self.get_velocity_grid(model)
        vel_bc = self.get_barycentric_velocity(model)

        # Chunking, line width and vsini in m/s
        chunk_mode = self.get_chunk_mode()
        line_width = self.get_line_width()
        vsini = self.get_vsini(model)

        # Per-chunk RVs and CCFs
        rvccf_table = run_ccf_line_mask_for_fiber(
            spectrum=spectrum,
            lines_by_order=lines_by_order,
            vel_grid=vel_grid,
            vel_bc=vel_bc,
            chunk_mode=chunk_mode,
            line_width=line_width,
            vsini=vsini,
            interp=self.mask_interp,
            max_cores=self.max_cores,
        )

        # The exposure's MBJD and BERV from the barycentric correction, the same for every chunk
        barycorr = getattr(model, f"barycorr_fib{fiber}")
        rvccf_table["MBJDW"] = barycorr["MBJD"][0]
        rvccf_table["BERVW"] = barycorr["BERV"][0]

        return rvccf_table

    def run_algorithm_template(self, *args, **kwargs):
        raise NotImplementedError("Not implemented yet")
        #

    def combine_chunk_rvs(self, output_model: datamodels.L2Model, fiber: str) -> None:
        """
        Combines the chunk RVs of one fiber into its RV, marks the chunks used, and writes the ``RVCCFAVG_FIB*`` table.

        It reads the fiber's ``rvccf_fib{fiber}`` table from ``output_model``. The RV is the mean
        of the chunk RVs weighted by the WEIGHT column, the summed mask weight of each chunk's
        lines, which is the same at every RV and signal-to-noise; the RV errors are not used as
        weights. Every chunk with a finite RV, a finite RV_ERR and a positive weight is used,
        except the chunks rejected by ``rv_outlier_sigma`` (``None`` rejects none). The error is
        the propagated error of the weighted mean, :math:`\\sqrt{\\sum w_i^2 \\sigma_i^2} / \\sum w_i`.

        The INLIER column of ``rvccf_fib{fiber}`` is set to 1 for the chunks used and 0 for the
        others, and ``rvccfavg_fib{fiber}`` is set to a one-row table with the RV and its error,
        and these values over the chunks used, so no outlier enters any of them: FWHM and
        FWHM_ERR, and BIS and BIS_ERR, combined like the RV
        (:func:`~hispecdrp.primitives.utils.ccf.rv_combine_utils.calc_weighted_mean`), the BIS over
        the chunks used whose BIS and BIS_ERR are finite (NaN if none); WAVECENTER, MBJDW and
        BERVW, the unweighted means of those columns; and CCF, the mean of the CCFs weighted by
        WEIGHT, on the grid of VEL_MIN, VEL_MAX and VEL_STEP. RESOLUTION, TELL_ABS, RV_ABS and
        RV_ABS_ERR are not computed yet and are NaN.

        Parameters
        ----------
        output_model : datamodels.L2Model
            The output model, which holds the ``rvccf_fib{fiber}`` table.
        fiber : str
            The fiber index (e.g. "1").
        """

        # The chunk RVs, errors and weights of the fiber
        table = getattr(output_model, f"rvccf_fib{fiber}")
        rvs = np.asarray(table["RV"], dtype=np.float64)
        rv_errs = np.asarray(table["RV_ERR"], dtype=np.float64)
        weights = np.asarray(table["WEIGHT"], dtype=np.float64)
        wavelengths = np.asarray(table["WAVECENTER"], dtype=np.float64)
        mbjds = np.asarray(table["MBJDW"], dtype=np.float64)
        bervs = np.asarray(table["BERVW"], dtype=np.float64)

        # The chunks that can be combined, less the outliers
        inlier = np.isfinite(rvs) & np.isfinite(rv_errs) & (weights > 0)
        if self.rv_outlier_sigma is not None and np.any(inlier):
            not_outlier, _, _ = combine_rvs_median_mad(
                rvs,
                np.where(inlier, rv_errs, np.nan),
                self.rv_outlier_sigma,
            )
            inlier &= not_outlier
        table["INLIER"] = inlier.astype(np.uint8)

        # Over the chunks used only: the RV, FWHM and BIS, each the WEIGHT-weighted mean with its
        # error (calc_weighted_mean), the mean WAVECENTER and the weighted mean CCF. The BIS uses
        # the chunks used whose BIS and BIS_ERR could be measured.
        fwhms = np.asarray(table["FWHM"], dtype=np.float64)
        fwhm_errs = np.asarray(table["FWHM_ERR"], dtype=np.float64)
        bises = np.asarray(table["BIS"], dtype=np.float64)
        bis_errs = np.asarray(table["BIS_ERR"], dtype=np.float64)
        bis_used = inlier & np.isfinite(bises) & np.isfinite(bis_errs)
        bis, bis_err = np.nan, np.nan
        if np.any(bis_used):
            bis, bis_err = calc_weighted_mean(
                bises[bis_used],
                bis_errs[bis_used],
                weights[bis_used],
            )
        if np.any(inlier):
            w = weights[inlier]
            rv, rv_err = calc_weighted_mean(rvs[inlier], rv_errs[inlier], w)
            fwhm, fwhm_err = calc_weighted_mean(fwhms[inlier], fwhm_errs[inlier], w)
            wavelength = np.mean(wavelengths[inlier])
            mbjd = np.mean(mbjds[inlier])
            berv = np.mean(bervs[inlier])
            ccfs = np.stack(table["CCF"][inlier])
            ccf = np.sum(w[:, None] * ccfs, axis=0) / np.sum(w)
            vel_min, vel_max, vel_step = (
                table["VEL_MIN"][0],
                table["VEL_MAX"][0],
                table["VEL_STEP"][0],
            )
        else:
            logger.warning(f"No chunk RVs to combine for fiber {fiber}.")
            rv, rv_err, wavelength, fwhm, fwhm_err = np.nan, np.nan, np.nan, np.nan, np.nan
            mbjd, berv = np.nan, np.nan
            ccf = np.array([], dtype=np.float64)
            vel_min, vel_max, vel_step = np.nan, np.nan, np.nan
        logger.info(
            f"Stellar RV fiber {fiber}: RV = {rv:.2f} +/- {rv_err:.2f} m/s from {np.sum(inlier)}/{len(rvs)} chunks",
        )

        # The CCF column holds one array
        ccf_col = np.empty(1, dtype=object)
        ccf_col[0] = ccf

        avg_table = astropy.table.Table(
            {
                "MBJDW": [mbjd],
                "BERVW": [berv],
                "RV": [rv],
                "RV_ERR": [rv_err],
                "WAVECENTER": [wavelength],
                "FWHM": [fwhm],
                "FWHM_ERR": [fwhm_err],
                "BIS": [bis],
                "BIS_ERR": [bis_err],
                "RESOLUTION": [np.nan],
                "TELL_ABS": [np.nan],
                "RV_ABS": [np.nan],
                "RV_ABS_ERR": [np.nan],
                "VEL_MIN": [vel_min],
                "VEL_MAX": [vel_max],
                "VEL_STEP": [vel_step],
                "CCF": ccf_col,
            },
        )
        setattr(output_model, f"rvccfavg_fib{fiber}", avg_table)

    def _create_preview(self):
        """
        Makes the preview page from the ``RVCCF_FIB*`` table of the fiber (:func:`create_stellar_rv_preview`).
        """
        create_stellar_rv_preview(self)


def get_target_line_mask(model) -> LineMask:
    """
    Returns the intrinsic PHOENIX line mask nearest to the target's Gaia Teff and logg.

    The Teff is ``model.meta.target_gaia_teff`` and the logg is ``model.meta.target_gaia_logg``,
    both from Gaia DR3 GSP-Phot. A missing logg falls back to 4.5, with a warning. The
    metallicity is solar, because GSP-Phot metallicities are biased for individual stars. The
    mask comes from
    :func:`~hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template`, which uses
    the nearest PHOENIX grid model and caches the mask in ``line_masks/stars/`` under ``HISPECDRP_CACHE``.

    Raises
    ------
    ValueError
        If the target has no Gaia Teff.
    """

    # Get the stellar params from the model or the Gaia metadata
    star_params = get_target_stellar_params(model)

    # Create the line mask based on the stellar parameters
    line_mask = make_line_mask_from_template(star_params)

    return line_mask


def get_target_stellar_params(model) -> dict:
    """
    Returns a dict of stellar parameters for the target, using Gaia DR3 GSP-Phot metadata.

    The dict has keys ``teff``, ``logg``, ``metallicity``, and ``alpha``. Missing logg falls
    back to 4.5 with a warning. Metallicity is set to solar, and alpha enhancement is set to zero for now.

    Parameters
    ----------
    model : DataModel
        The input data model with Gaia metadata.

    Returns
    -------
    dict
        A dictionary with keys ``teff``, ``logg``, ``metallicity``, and ``alpha`` containing the corresponding stellar parameters.
    """

    # Effective temperature
    teff = model.meta.target_gaia_teff
    if teff is None or not np.isfinite(teff):
        raise ValueError(
            "The target has no Gaia Teff (meta.target_gaia_teff), so no PHOENIX line mask can be "
            "picked. Pass a mask to StellarRVCCFPrimitive with mask=.",
        )

    # Logg
    logg = model.meta.target_gaia_logg
    if logg is None or not np.isfinite(logg):
        default_logg = 4.5
        logger.warning(
            f"The target has no Gaia logg; using logg = {default_logg} for the PHOENIX line mask.",
        )
        logg = default_logg

    # Metallicity is solar and alpha=0 until needed
    metallicity = 0.0
    alpha = 0.0

    return {
        "teff": teff,
        "logg": logg,
        "metallicity": metallicity,
        "alpha": alpha,
    }


def get_star_fiber(model: datamodels.L2Model) -> int | None:
    """
    Determine which fiber contains the star based on ``model.meta.object_fiber<N>`` == 'SCIENCE'.

    Parameters
    ----------
    model : datamodels.L2Model
        The input data model with fiber metadata.

    Returns
    -------
    int or None
        The fiber number (1, 2, or 3) that contains the star, or None if no fiber is marked as 'SCIENCE'.
    """
    for fiber in model.fibers:
        obj = getattr(model.meta, f"object_fiber{fiber}", None)
        if isinstance(obj, str):
            if obj.lower() == "science":
                return fiber
    return None
