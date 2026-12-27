"""Cross-correlation (CCF) and radial-velocity utilities.

The canonical overview of the CCF algorithms and conventions lives in the documentation:
``docs/source/algorithms/stellar_rvs_ccf.rst``.
"""

import logging
import math

from astropy.table import Table
import numpy as np

from hispecdrp.utils.physical_constants import C_M_S

from ....utils.parallelization_utils import (
    njit,
    numba_thread_scope,
    prange,
)
from ..cubic_spline import cubic_spline_build
from ..lanczos import get_lanczos_integral_weights, get_lanczos_weights
from ..spectral_utils import doppler_shift_wave
from .ccf_fitting import calc_ccf_metrics
from .ccf_spline import _interp_var_linear, compute_ccf_spline
from .line_masks import ORDER_EDGE_PIXELS, LineMask, drop_order_edge_lines


logger = logging.getLogger(__name__)


def median_pixel_dv_m_s(wave_um: np.ndarray) -> float:
    """Returns the median width of the pixels in m/s, from their wavelengths in microns."""
    return C_M_S * np.median(np.abs(np.diff(wave_um))) / np.median(wave_um)


@njit(cache=True, parallel=True)
def _calc_mask_ccf_chunks_numba(
    wave_2d: np.ndarray,
    spec_2d: np.ndarray,
    err_2d: np.ndarray,
    n_pix_arr: np.ndarray,
    vel_grid: np.ndarray,
    vel_bc: float,
    line_center_2d: np.ndarray,
    line_left_2d: np.ndarray,
    line_right_2d: np.ndarray,
    line_weight_2d: np.ndarray,
    n_line_arr: np.ndarray,
    interp_order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns the line-mask CCF of every chunk and its error, with the spectrum read by Lanczos or linear interpolation.

    At trial velocity :math:`v`, a line at rest wavelength :math:`\\lambda` lands at
    :math:`\\lambda\\,(1+v/c)/(1+v_{\\rm bc}/c)`. A delta line (right edge at its left edge)
    reads the interpolated spectrum at its shifted center
    (:func:`~hispecdrp.primitives.utils.lanczos.get_lanczos_weights`). A tophat line takes the
    mean of the interpolated spectrum over its shifted edges, cut to the chunk's pixels, from the
    exact integral of the interpolant
    (:func:`~hispecdrp.primitives.utils.lanczos.get_lanczos_integral_weights`). An
    ``interp_order`` of 1 is linear interpolation and 3 is Lanczos-3.

    Either way the line's flux is a weighted sum of pixel values,
    :math:`F_j = \\sum_m L^{(j)}_m G_m`. The CCF is the weighted mean
    :math:`C = \\sum_j w_j F_j / W` over the lines that land in the chunk, with
    :math:`W = \\sum_j w_j`. Its error is :math:`\\sqrt{\\sum_j w_j^2 \\sigma_j^2} / W`, where
    :math:`\\sigma_j^2` is the pixel variance linearly interpolated at the line's shifted center,
    for tophat lines too, as in the spline CCF.

    Parameters
    ----------
    wave_2d, spec_2d, err_2d : np.ndarray
        The wavelengths in microns, in increasing order, the flux and the flux errors of each
        chunk's pixels, of shape ``(Nchunks, Npix)``, padded past ``n_pix_arr``.
    n_pix_arr : np.ndarray
        The number of pixels of each chunk.
    vel_grid : np.ndarray
        The trial velocities in m/s.
    vel_bc : float
        The barycentric velocity in m/s.
    line_center_2d, line_left_2d, line_right_2d, line_weight_2d : np.ndarray
        The rest-frame centers and edges in microns and the weights of each chunk's lines, of
        shape ``(Nchunks, Nlines)``, padded past ``n_line_arr``.
    n_line_arr : np.ndarray
        The number of lines of each chunk.
    interp_order : int
        1 for linear interpolation, or the Lanczos order.

    Returns
    -------
    ccf, ccf_err : np.ndarray
        The CCF and its error, of shape ``(Nchunks, Nvel)``; NaN at velocities where no line
        lands in the chunk.
    """
    n_chunk = wave_2d.shape[0]
    n_vel = vel_grid.shape[0]
    ccf = np.full((n_chunk, n_vel), np.nan, dtype=np.float64)
    ccf_err = np.full((n_chunk, n_vel), np.nan, dtype=np.float64)

    for ic in prange(n_chunk):
        n_pix = n_pix_arr[ic]
        wave = wave_2d[ic, :n_pix]
        spec = spec_2d[ic, :n_pix]
        var_pix = err_2d[ic, :n_pix] ** 2
        chunk_lo = wave[0]
        chunk_hi = wave[n_pix - 1]
        # The interpolation weights of one line: up to 2 * interp_order for a delta line, and
        # at most one per pixel for a tophat line
        point_weights = np.empty(2 * interp_order, dtype=np.float64)
        tophat_weights = np.empty(n_pix, dtype=np.float64)
        for iv in range(n_vel):
            shift = (1.0 + vel_grid[iv] / C_M_S) / (1.0 + vel_bc / C_M_S)
            total = 0.0
            w_sum = 0.0
            var_sum = 0.0
            for j in range(n_line_arr[ic]):
                left = line_left_2d[ic, j] * shift
                right = line_right_2d[ic, j] * shift
                if right > left:
                    # A tophat line, cut to the chunk's pixels
                    if right < chunk_lo or left > chunk_hi:
                        continue
                    left = max(left, chunk_lo)
                    right = min(right, chunk_hi)
                    if right <= left:
                        continue
                    s, k = get_lanczos_integral_weights(
                        left,
                        right,
                        wave,
                        n_pix,
                        interp_order,
                        tophat_weights,
                    )
                    weights = tophat_weights
                else:
                    # A delta line, read at its shifted center
                    center = line_center_2d[ic, j] * shift
                    if center < chunk_lo or center > chunk_hi:
                        continue
                    s, k = get_lanczos_weights(center, wave, n_pix, interp_order, point_weights)
                    weights = point_weights
                if s < 0:
                    continue
                w_line = line_weight_2d[ic, j]
                flux = 0.0
                for t in range(k):
                    flux += weights[t] * spec[s + t]
                var_line = _interp_var_linear(wave, var_pix, line_center_2d[ic, j] * shift)
                total += w_line * flux
                w_sum += w_line
                var_sum += w_line * w_line * var_line
            if w_sum > 0.0:
                ccf[ic, iv] = total / w_sum
                ccf_err[ic, iv] = math.sqrt(var_sum) / w_sum
    return ccf, ccf_err


def rv_per_chunks_line_mask(
    wave_um: np.ndarray,
    spec: np.ndarray,
    spec_err: np.ndarray,
    dq_bad_mask: np.ndarray,
    mask_lines: LineMask,
    chunk_mode: str,
    vel_grid: np.ndarray,
    vel_bc: float,
    interp: str,
    line_width_m_s: float,
    vsini: float,
    max_cores: int | None = None,
) -> tuple[np.ndarray, ...]:
    """
    Returns the RV, RV error, weight, FWHM, BIS, CCF and wavelength range of every chunk of one echelle order.

    The window of a line runs from its left edge, shifted to the lowest velocity of ``vel_grid``,
    to its right edge, shifted to the highest. The lines whose window leaves the order's usable
    pixels (its good pixels without ``ORDER_EDGE_PIXELS`` at each end) are dropped first
    (:func:`~hispecdrp.primitives.utils.ccf.line_masks.drop_order_edge_lines`). Then every line
    with a bad pixel in its window is dropped, in either ``chunk_mode``, so no line is read across
    a bad pixel. The interpolation of a kept line reads only good pixels, so it bridges bad pixels
    just outside the window.

    The order is cut into chunks by ``chunk_mode``. ``"lbl"`` gives one chunk per kept line,
    which holds only that line and the good pixels of its window, plus the good pixels the
    interpolation kernel reaches past each end of the window (1 for ``"linear"``, 3 for
    ``"lanczos"``), so the line has its full kernel at every velocity of the grid. The windows of
    close lines overlap and share pixels. ``"order"`` gives one chunk for the whole order, with
    all of its kept lines and all of its good pixels. The chunks are returned longest wavelength
    first.

    With ``interp="lanczos"`` or ``"linear"``, the CCF of every chunk is computed from its own
    pixels in one Numba batch (:func:`_calc_mask_ccf_chunks_numba`). With ``"spline"``, every
    chunk's lines read one cubic spline through the usable pixels of the order, with the line set
    frozen at the grid center (:func:`~hispecdrp.primitives.utils.ccf.ccf_spline.compute_ccf_spline`).

    The mask CCF of a star dips at its RV. The negative of each chunk's CCF, which peaks there, is
    fitted once with an unweighted Gaussian started at the grid center, whose center is bounded to
    within 20% of the grid's span of the grid center and whose FWHM is bounded between 0.5 and 4
    times the mean observed FWHM of the chunk's lines, each line's ``LINE_WIDTH`` and ``vsini``
    added in quadrature, or between 1 km/s and 80% of the grid's span when the mask has no
    ``LINE_WIDTH``, by
    :func:`~hispecdrp.primitives.utils.ccf.ccf_fitting.calc_ccf_metrics`. Its RV and FWHM errors
    come from the Fisher matrix of the fitted Gaussian with the CCF errors and the oversampling
    correction, and are zero for a noiseless spectrum. A chunk whose fit gives no RV is dropped.

    Parameters
    ----------
    wave_um, spec, spec_err : np.ndarray
        The wavelengths in microns, which increase along the order, the flux and the flux
        errors of the order's pixels.
    dq_bad_mask : np.ndarray
        True for the pixels to leave out.
    mask_lines : LineMask
        The lines of this order, with rest-frame centers in microns and optionally a ``LINE_WIDTH``
        column.
    chunk_mode : str
        How the order is cut into chunks: ``"lbl"`` or ``"order"``.
    vel_grid : np.ndarray
        The uniform velocity grid of the CCF in m/s, from
        :meth:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive.get_velocity_grid`.
    vel_bc : float
        The barycentric velocity in m/s.
    interp : str
        How the spectrum is read at the shifted lines: ``"lanczos"`` (Lanczos-3), ``"linear"`` or
        ``"spline"``.
    line_width_m_s : float
        The full width in m/s of every mask line, centered on the line; 0 makes every line a
        delta function.
    vsini : float
        The projected rotation velocity of the star in m/s, which broadens every line beyond its
        ``LINE_WIDTH`` in the FWHM bounds of the Gaussian fits.
    max_cores : int or None, optional
        The most Numba threads for :func:`_calc_mask_ccf_chunks_numba`
        (:func:`~hispecdrp.utils.parallelization_utils.numba_thread_scope`).

    Returns
    -------
    rvs, rv_errs : np.ndarray
        The RV of each chunk in m/s, the center of its Gaussian fit, and its error.
    weights : np.ndarray
        The summed mask weight of each chunk's kept lines.
    centers : np.ndarray
        The center wavelength of each chunk in microns: its line's observed wavelength for
        ``"lbl"``, else the middle of its wavelength range.
    ccf_2d : np.ndarray
        The CCF of each chunk, of shape ``(Nchunks, Nvel)``, which dips at the RV.
    wl_lo, wl_hi : np.ndarray
        The lowest and highest wavelengths of each chunk's pixels in microns.
    n_good : np.ndarray
        The number of good pixels of each chunk.
    fwhms, fwhm_errs : np.ndarray
        The FWHM of each chunk's Gaussian fit in m/s and its Cramér-Rao error.
    bis, bis_errs : np.ndarray
        The bisector inverse slope of each chunk's CCF in m/s and its error, NaN where it can't
        be measured.
    line_fwhms : np.ndarray
        The mean observed FWHM of each chunk's lines in m/s, each line's ``LINE_WIDTH`` and
        ``vsini`` added in quadrature, which bounds its fitted FWHM, NaN when the mask has no
        ``LINE_WIDTH``.
    """
    w, s, e = wave_um, spec, spec_err

    vel_lo = vel_grid[0]
    vel_hi = vel_grid[-1]
    vel_center = 0.5 * (vel_lo + vel_hi)

    def _empty():
        z = np.array([], dtype=np.float64)
        return (
            z,
            z,
            z,
            z,
            np.empty((0, len(vel_grid))),
            z,
            z,
            np.array([], dtype=np.int32),
            z,
            z,
            z,
            z,
            z,
        )

    good_pix = ~dq_bad_mask & np.isfinite(w) & np.isfinite(s) & np.isfinite(e)

    # The wavelength range of the order's good pixels, leaving out ORDER_EDGE_PIXELS at each end. A
    # line that leaves it anywhere on the velocity grid runs off the detector and is dropped,
    # whatever chunk_mode is. When run_ccf_line_mask_for_fiber has already picked the lines
    # with filter_lines, this drops none of them unless the grid is centered more than
    # MAX_BERV_M_S from the star's systemic velocity.
    usable = good_pix.copy()
    usable[:ORDER_EDGE_PIXELS] = False
    usable[-ORDER_EDGE_PIXELS:] = False
    if not np.any(usable):
        return _empty()
    w_good_min, w_good_max = np.min(w[usable]), np.max(w[usable])
    mask_lines = drop_order_edge_lines(
        mask_lines,
        w_good_min,
        w_good_max,
        vel_lo,
        vel_hi,
        vel_bc,
        line_width_m_s,
    )
    if len(mask_lines) == 0:
        return _empty()

    # The window of each line runs from its left edge at the lowest velocity of the grid to its
    # right edge at the highest. A line with a bad pixel in its window is dropped, so no line is
    # read across a bad pixel. The interpolation of a kept line still reads only good pixels, so
    # it bridges bad pixels just outside the window.
    half_width = 0.5 * line_width_m_s / C_M_S
    line_centers = mask_lines["CENTER"].data
    window_lo = doppler_shift_wave(line_centers * (1.0 - half_width), vel_lo, vel_bc)
    window_hi = doppler_shift_wave(line_centers * (1.0 + half_width), vel_hi, vel_bc)
    w_bad = w[~good_pix]
    has_bad = np.array(
        [np.any((w_bad >= lo) & (w_bad <= hi)) for lo, hi in zip(window_lo, window_hi)],
        dtype=bool,
    )
    mask_lines = mask_lines[~has_bad]
    window_lo = window_lo[~has_bad]
    window_hi = window_hi[~has_bad]
    if len(mask_lines) == 0:
        return _empty()

    # The pixels and lines of each chunk, longest wavelength first
    chunks = []
    if chunk_mode == "lbl":
        # Each line's chunk holds only that line and the good pixels of its window, plus the
        # good pixels the interpolation kernel reaches past each end of the window: 1 for linear
        # and 3 for Lanczos-3. Without them, the window's first and last pixels sit up to a pixel
        # inside its edges, and a line shifted to the ends of the grid falls off the chunk.
        reach = 0
        if interp == "linear":
            reach = 1
        elif interp == "lanczos":
            reach = 3
        good_idx = np.flatnonzero(good_pix)
        w_good = w[good_idx]
        lam_obs = doppler_shift_wave(mask_lines["CENTER"].data, vel_center, vel_bc)
        for k in np.argsort(lam_obs)[::-1]:
            first = np.searchsorted(w_good, window_lo[k], side="left")
            last = np.searchsorted(w_good, window_hi[k], side="right")
            in_chunk = good_idx[max(first - reach, 0) : last + reach]
            chunks.append(
                (
                    w[in_chunk],
                    s[in_chunk],
                    e[in_chunk],
                    mask_lines[k : k + 1],
                    lam_obs[k],
                    len(in_chunk),
                ),
            )
    else:
        # The whole order is one chunk with all of its kept lines
        wl_center = 0.5 * (np.nanmin(w) + np.nanmax(w))
        chunks.append(
            (w[good_pix], s[good_pix], e[good_pix], mask_lines, wl_center, np.sum(good_pix)),
        )

    n_chunk_valid = len(chunks)
    if interp == "spline":
        # Every chunk's lines read one spline through the usable pixels of the order
        w_usable, s_usable, e_usable = w[usable], s[usable], e[usable]
        dq_usable = np.zeros(len(w_usable), dtype=np.int32)
        order_spline = cubic_spline_build(w_usable, s_usable)
        ccf_rows = np.full((n_chunk_valid, len(vel_grid)), np.nan, dtype=np.float64)
        ccf_err_rows = np.full((n_chunk_valid, len(vel_grid)), np.nan, dtype=np.float64)
        for i, (_, _, _, mask_c, _, _) in enumerate(chunks):
            line_centers = mask_c["CENTER"].data
            line_weights = mask_c["WEIGHT"].data
            line_lefts = line_centers * (1.0 - half_width)
            line_rights = line_centers * (1.0 + half_width)
            _, ccf_rows[i], ccf_err_rows[i] = compute_ccf_spline(
                w_usable,
                s_usable,
                e_usable,
                dq_usable,
                line_centers,
                line_weights,
                vel_grid=vel_grid,
                vel_bc=vel_bc,
                use_variance=True,
                line_set_velocity=vel_center,
                line_lefts=line_lefts,
                line_rights=line_rights,
                spline=order_spline,
            )
    else:
        # The chunks' pixels and lines, padded to the largest chunk for the Numba batch
        interp_order = 1 if interp == "linear" else 3
        n_pix_max = max(len(c[0]) for c in chunks)
        n_line_max = max(len(c[3]) for c in chunks)
        wave_2d = np.full((n_chunk_valid, n_pix_max), np.nan, dtype=np.float64)
        spec_2d = np.zeros((n_chunk_valid, n_pix_max), dtype=np.float64)
        err_2d = np.zeros((n_chunk_valid, n_pix_max), dtype=np.float64)
        n_pix_arr = np.zeros(n_chunk_valid, dtype=np.int64)
        line_center_2d = np.zeros((n_chunk_valid, n_line_max), dtype=np.float64)
        line_left_2d = np.zeros((n_chunk_valid, n_line_max), dtype=np.float64)
        line_right_2d = np.zeros((n_chunk_valid, n_line_max), dtype=np.float64)
        line_weight_2d = np.zeros((n_chunk_valid, n_line_max), dtype=np.float64)
        n_line_arr = np.zeros(n_chunk_valid, dtype=np.int64)
        for i, (w_c, s_c, e_c, mask_c, _, _) in enumerate(chunks):
            n_pix_arr[i] = len(w_c)
            wave_2d[i, : len(w_c)] = w_c
            spec_2d[i, : len(w_c)] = s_c
            err_2d[i, : len(w_c)] = e_c
            n_line_arr[i] = len(mask_c)
            line_centers = mask_c["CENTER"].data
            line_center_2d[i, : len(mask_c)] = line_centers
            line_left_2d[i, : len(mask_c)] = line_centers * (1.0 - half_width)
            line_right_2d[i, : len(mask_c)] = line_centers * (1.0 + half_width)
            line_weight_2d[i, : len(mask_c)] = mask_c["WEIGHT"].data

        with numba_thread_scope(max_cores):
            ccf_rows, ccf_err_rows = _calc_mask_ccf_chunks_numba(
                wave_2d,
                spec_2d,
                err_2d,
                n_pix_arr,
                vel_grid,
                vel_bc,
                line_center_2d,
                line_left_2d,
                line_right_2d,
                line_weight_2d,
                n_line_arr,
                interp_order,
            )

    # One Gaussian fit per chunk started at the grid center, with the RV and FWHM errors from the
    # Fisher matrix of the fitted Gaussian and the Queloz BIS. The pixel width is the median over
    # the chunk's pixels. The fitted FWHM is bounded by the mean observed FWHM of the chunk's lines,
    # each line's LINE_WIDTH (km/s) and vsini added in quadrature, or NaN when the mask has no
    # widths, which calc_ccf_metrics bounds by the velocity grid instead.
    line_fwhms = np.full(len(chunks), np.nan)
    if "LINE_WIDTH" in mask_lines.colnames:
        for i, c in enumerate(chunks):
            observed_widths = np.hypot(1000.0 * c[3]["LINE_WIDTH"].data, vsini)
            line_fwhms[i] = np.mean(observed_widths)
    rvs = np.full(n_chunk_valid, np.nan, dtype=np.float64)
    rv_errs = np.full(n_chunk_valid, np.nan, dtype=np.float64)
    fwhms = np.full(n_chunk_valid, np.nan, dtype=np.float64)
    fwhm_errs = np.full(n_chunk_valid, np.nan, dtype=np.float64)
    bis = np.full(n_chunk_valid, np.nan, dtype=np.float64)
    bis_errs = np.full(n_chunk_valid, np.nan, dtype=np.float64)
    for i in range(n_chunk_valid):
        pix_size = median_pixel_dv_m_s(chunks[i][0])
        # The mask CCF dips at the star's RV; the fit sees its negative, which peaks there
        metrics = calc_ccf_metrics(
            vel_grid,
            -ccf_rows[i],
            vel_center,
            line_fwhms[i],
            ccf_err=ccf_err_rows[i],
            pix_size=pix_size,
            absorption=False,
            calc_bis=True,
        )
        rvs[i] = metrics.rv
        rv_errs[i] = metrics.rv_err
        fwhms[i] = metrics.fwhm
        fwhm_errs[i] = metrics.fwhm_err
        if metrics.bis is not None:
            bis[i] = metrics.bis
        if metrics.bis_err is not None:
            bis_errs[i] = metrics.bis_err

    # The chunks with an RV
    keep = np.isfinite(rvs)
    if not np.any(keep):
        return _empty()
    centers = np.array([c[4] for c in chunks])
    wl_lo = np.array([c[0][0] for c in chunks])
    wl_hi = np.array([c[0][-1] for c in chunks])
    n_good = np.array([c[5] for c in chunks], dtype=np.int32)
    weights = np.array([np.sum(c[3]["WEIGHT"].data) for c in chunks])
    return (
        rvs[keep],
        rv_errs[keep],
        weights[keep],
        centers[keep],
        ccf_rows[keep],
        wl_lo[keep],
        wl_hi[keep],
        n_good[keep],
        fwhms[keep],
        fwhm_errs[keep],
        bis[keep],
        bis_errs[keep],
        line_fwhms[keep],
    )


def run_ccf_line_mask_for_fiber(
    spectrum: dict[int, dict[str, np.ndarray]],
    lines_by_order: dict[int, LineMask],
    vel_grid: np.ndarray,
    vel_bc: float,
    chunk_mode: str,
    line_width: float,
    vsini: float,
    interp: str,
    max_cores: int | None = None,
) -> Table:
    """
    Runs the line-mask CCF on every chunk of every order of one fiber and returns the per-chunk RVs and CCFs as an ``RVCCF_FIB*`` table.

    Each order is cut into chunks by ``chunk_mode``. The CCF of each chunk is computed on
    ``vel_grid`` with the lines of its order, from the pixels whose data-quality flag is 0, and
    the RV of the chunk is the center of a Gaussian fit to its CCF (:func:`rv_per_chunks_line_mask`).
    With ``interp="spline"`` the spectrum is read from a cubic spline of the pixels, and with
    ``"lanczos"`` or ``"linear"`` with Lanczos-3 or linear interpolation.

    Parameters
    ----------
    spectrum : dict of int to dict of str to np.ndarray
        The spectrum of each order to process, with the keys ``"wave"`` (µm), ``"spec"``,
        ``"err"`` and ``"dq"``, from
        :func:`~hispecdrp.primitives.utils.spectral_utils.get_fiber_spectrum`.
    lines_by_order : dict of int to LineMask
        The lines each order uses, from
        :func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_lines`.
    vel_grid : np.ndarray
        The uniform velocity grid of the CCF in m/s. Its ends set each line's window, and its
        center seeds the Gaussian fits.
    vel_bc : float
        The barycentric velocity in m/s.
    chunk_mode : str
        How each order is cut into chunks: ``"lbl"`` gives one chunk per line and ``"order"`` one
        chunk per order.
    line_width : float
        The full width in m/s of every mask line, 0 for delta lines.
    vsini : float
        The projected rotation velocity of the star in m/s, which broadens every line beyond its
        ``LINE_WIDTH`` in the FWHM bounds of the Gaussian fits.
    interp : str
        How the spectrum is interpolated between pixels: ``"spline"``, ``"lanczos"`` or
        ``"linear"``.
    max_cores : int or None, optional
        The most Numba threads used with ``"lanczos"`` and ``"linear"``. None lets
        :func:`~hispecdrp.utils.parallelization_utils.resolve_numba_threads` choose.

    Returns
    -------
    astropy.table.Table
        One row per chunk, with the ``RVCCF_FIB*`` columns RV, RV_ERR, WEIGHT, ORDER, WAVEMIN,
        WAVECENTER, WAVEMAX, FWHM, FWHM_ERR, LINE_FWHM, BIS, BIS_ERR, INLIER, CHUNK_ID, N_GOOD,
        VEL_MIN, VEL_MAX, VEL_STEP and CCF. WEIGHT is the summed mask weight of the chunk's lines that were kept, WAVEMIN and
        WAVEMAX are the lowest and highest wavelengths of the chunk's pixels, LINE_FWHM is the
        mean observed FWHM of the chunk's lines in m/s, each line's LINE_WIDTH and vsini added in
        quadrature, which bounds its fitted FWHM (NaN when the mask has no LINE_WIDTH), and INLIER is 1
        for every chunk.

    Raises
    ------
    ValueError
        If ``interp`` is not ``"spline"``, ``"lanczos"`` or ``"linear"``.
    """
    if interp not in ("spline", "lanczos", "linear"):
        raise ValueError(f"interp must be 'spline', 'lanczos' or 'linear', got {interp!r}.")

    # The step of the velocity grid
    vel_step = vel_grid[1] - vel_grid[0]

    rvs = []
    rv_errs = []
    weights = []
    orders = []
    wavelengths = []
    wavelengths_lo = []
    wavelengths_hi = []
    fwhms = []
    fwhm_errs = []
    line_fwhms = []
    bis = []
    bis_errs = []
    n_good = []
    ccfs = []
    for order, s in spectrum.items():
        # The lines and good pixels of this order
        lines = lines_by_order[order]
        bad = s["dq"] != 0

        # Per-chunk RVs and CCFs of this order
        out = rv_per_chunks_line_mask(
            s["wave"],
            s["spec"],
            s["err"],
            bad,
            lines,
            chunk_mode=chunk_mode,
            vel_grid=vel_grid,
            vel_bc=vel_bc,
            interp=interp,
            line_width_m_s=line_width,
            vsini=vsini,
            max_cores=max_cores,
        )
        (
            order_rvs,
            order_errs,
            order_weights,
            centers,
            ccf_2d,
            wl_lo,
            wl_hi,
            order_n_good,
            order_fwhms,
            order_fwhm_errs,
            order_bis,
            order_bis_err,
            order_line_fwhms,
        ) = out

        rvs.extend(order_rvs)
        weights.extend(order_weights)
        rv_errs.extend(order_errs)
        orders.extend([order] * len(order_rvs))
        wavelengths.extend(centers)
        wavelengths_lo.extend(wl_lo)
        wavelengths_hi.extend(wl_hi)
        fwhms.extend(order_fwhms)
        fwhm_errs.extend(order_fwhm_errs)
        line_fwhms.extend(order_line_fwhms)
        bis.extend(order_bis)
        bis_errs.extend(order_bis_err)
        n_good.extend(order_n_good)
        ccfs.extend(ccf_2d)

    # The CCF column holds one array per row
    Nchunks = len(rvs)
    ccf_col = np.empty(Nchunks, dtype=object)
    for i in range(Nchunks):
        ccf_col[i] = ccfs[i]

    # Column arrays, in the dtypes of the RVCCF_FIB* schema
    rvs = np.array(rvs)
    rv_errs = np.array(rv_errs)
    weights = np.array(weights)
    orders = np.array(orders, dtype=np.int16)
    wavelengths = np.array(wavelengths)
    wavelengths_lo = np.array(wavelengths_lo)
    wavelengths_hi = np.array(wavelengths_hi)
    fwhms = np.array(fwhms)
    fwhm_errs = np.array(fwhm_errs)
    line_fwhms = np.array(line_fwhms)
    bis = np.array(bis)
    bis_errs = np.array(bis_errs)
    inlier = np.ones(Nchunks, dtype=np.uint8)
    chunk_id = np.arange(1, Nchunks + 1, dtype=np.int32)
    n_good = np.array(n_good, dtype=np.int32)
    vel_min = np.full(Nchunks, vel_grid[0])
    vel_max = np.full(Nchunks, vel_grid[-1])
    vel_steps = np.full(Nchunks, vel_step)

    logger.info("CCF line_mask: %d chunks in %d orders", Nchunks, len(spectrum))

    return Table(
        {
            "RV": rvs,
            "RV_ERR": rv_errs,
            "WEIGHT": weights,
            "ORDER": orders,
            "WAVEMIN": wavelengths_lo,
            "WAVECENTER": wavelengths,
            "WAVEMAX": wavelengths_hi,
            "FWHM": fwhms,
            "FWHM_ERR": fwhm_errs,
            "LINE_FWHM": line_fwhms,
            "BIS": bis,
            "BIS_ERR": bis_errs,
            "INLIER": inlier,
            "CHUNK_ID": chunk_id,
            "N_GOOD": n_good,
            "VEL_MIN": vel_min,
            "VEL_MAX": vel_max,
            "VEL_STEP": vel_steps,
            "CCF": ccf_col,
        },
    )
