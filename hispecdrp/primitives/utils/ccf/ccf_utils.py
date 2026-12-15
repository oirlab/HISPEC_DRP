"""Cross-correlation (CCF) and radial-velocity utilities.

The canonical overview of the CCF algorithms and conventions lives in the documentation:
``docs/source/algorithms/ccf.rst``.
"""
from __future__ import annotations

import logging
import math

import numpy as np

from astropy.table import Table

from hispecdrp.utils.physical_constants import C_M_S
from ..lanczos import get_lanczos_integral_weights, get_lanczos_weights
from .line_masks import ORDER_EDGE_PIXELS, LineMask, drop_order_edge_lines, restrict_mask_to_chunk
from ....utils.parallelization_utils import (
    njit,
    numba_thread_scope,
    prange,
)
from ..spectral_utils import doppler_shift_wave
from ..cubic_spline import cubic_spline_build
from .ccf_spline import compute_ccf_spline
from .ccf_fitting import calc_ccf_metrics


logger = logging.getLogger(__name__)


def build_line_mask_chunk_wavelength_intervals_line_by_line(
    wave_um: np.ndarray,
    mask_lines: LineMask,
    vel_center_m_s: float,
    vel_bc: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns the wavelength range and center of one chunk per mask line, the line's Voronoi cell in observed wavelength.

    Each line is placed at its observed wavelength at ``vel_center_m_s``,
    ``center * (1 + vel_center_m_s / c) / (1 + vel_bc / c)``, and the lines that land outside
    the wavelengths of ``wave_um`` are left out. A line's chunk runs from halfway to the line
    below it to halfway to the line above it; the first chunk starts at the order's lowest
    wavelength and the last ends at its highest.

    Parameters
    ----------
    wave_um : np.ndarray
        The wavelengths of the order's pixels in microns.
    mask_lines : LineMask
        The order's mask lines, with rest-frame centers in microns.
    vel_center_m_s : float
        The velocity in m/s at which the lines are placed, the center of the CCF grid.
    vel_bc : float
        The barycentric velocity in m/s.

    Returns
    -------
    wl_lo_um, wl_hi_um, chunk_center_wavelength_um : np.ndarray
        The lowest and highest wavelength of each chunk and its line's observed wavelength, in
        microns, in increasing wavelength.
    """
    w_min, w_max = np.nanmin(wave_um), np.nanmax(wave_um)
    lam_obs = np.sort(doppler_shift_wave(mask_lines.centers, vel_center_m_s, vel_bc))
    lam_obs = lam_obs[(lam_obs >= w_min) & (lam_obs <= w_max)]
    midpoints = 0.5 * (lam_obs[1:] + lam_obs[:-1])
    wl_lo = np.concatenate([[w_min], midpoints])
    wl_hi = np.concatenate([midpoints, [w_max]])
    return wl_lo, wl_hi, lam_obs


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
    :math:`W = \\sum_j w_j`. It is linear in the pixel values, :math:`C = \\sum_m c_m G_m` with
    :math:`c_m = \\sum_j w_j L^{(j)}_m / W`, so for independent pixel errors :math:`\\sigma_m`
    its error is :math:`\\sqrt{\\sum_m c_m^2 \\sigma_m^2}`. Lines that share pixels are
    co-added in :math:`c_m`.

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
        err = err_2d[ic, :n_pix]
        chunk_lo = wave[0]
        chunk_hi = wave[n_pix - 1]
        # The interpolation weights of one line: up to 2 * interp_order for a delta line, and
        # at most one per pixel for a tophat line
        point_weights = np.empty(2 * interp_order, dtype=np.float64)
        tophat_weights = np.empty(n_pix, dtype=np.float64)
        # The weight of each pixel in the CCF, c_m * W
        coef = np.empty(n_pix, dtype=np.float64)
        for iv in range(n_vel):
            shift = (1.0 + vel_grid[iv] / C_M_S) / (1.0 + vel_bc / C_M_S)
            coef[:] = 0.0
            total = 0.0
            w_sum = 0.0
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
                    s, k = get_lanczos_integral_weights(left, right, wave, n_pix, interp_order, tophat_weights)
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
                    coef[s + t] += w_line * weights[t]
                total += w_line * flux
                w_sum += w_line
            if w_sum > 0.0:
                ccf[ic, iv] = total / w_sum
                var = 0.0
                for m in range(n_pix):
                    var += (coef[m] * err[m]) ** 2
                ccf_err[ic, iv] = math.sqrt(var) / w_sum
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
    min_good_pixels: int,
    max_cores: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns the RV, RV error, BIS, CCF and wavelength range of every chunk of one echelle order.

    The order is cut into chunks by ``chunk_mode``: ``"lbl"`` gives one chunk per mask line,
    its Voronoi cell (:func:`build_line_mask_chunk_wavelength_intervals_line_by_line`) cut down to
    the band its center covers over ``vel_grid``, its observed wavelength at the grid center plus
    or minus the grid's half width. ``"order"`` gives one chunk for the whole order. The chunks
    are returned longest wavelength first.

    The lines that leave the order's usable pixels (its good pixels without ``ORDER_EDGE_PIXELS``
    at each end) anywhere on the grid are dropped first (:func:`~hispecdrp.primitives.utils.ccf.line_masks.drop_order_edge_lines`).
    A chunk is skipped when it has fewer than ``min_good_pixels`` good pixels, when its line's band
    leaves the usable pixels, or when no line can land in it
    (:func:`~hispecdrp.primitives.utils.ccf.line_masks.restrict_mask_to_chunk`).

    With ``interp="lanczos"`` or ``"linear"``, the CCF of every chunk is computed from its own
    pixels in one Numba batch (:func:`_calc_mask_ccf_chunks_numba`). With ``"spline"``, every
    chunk's lines read one cubic spline through the usable pixels of the order, with the line set
    frozen at the grid center (:func:`~hispecdrp.primitives.utils.ccf.ccf_spline.compute_ccf_spline`).

    Each chunk's CCF is negated, so the line is a peak, and fitted once with an unweighted
    Gaussian started at the grid center, by
    :func:`~hispecdrp.primitives.utils.ccf.ccf_fitting.calc_ccf_metrics`. Its error comes from
    the photon statistics of the CCF with the oversampling correction, and is zero for a
    noiseless spectrum. A chunk whose fit gives no RV is dropped.

    Parameters
    ----------
    wave_um, spec, spec_err : np.ndarray
        The wavelengths in microns, which increase along the order, the flux and the flux
        errors of the order's pixels.
    dq_bad_mask : np.ndarray
        True for the pixels to leave out.
    mask_lines : LineMask
        The lines of this order, with rest-frame centers in microns.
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
    min_good_pixels : int
        The fewest good pixels a chunk needs.
    max_cores : int or None, optional
        The most Numba threads for :func:`_calc_mask_ccf_chunks_numba`
        (:func:`~hispecdrp.utils.parallelization_utils.numba_thread_scope`).

    Returns
    -------
    rvs, rv_errs : np.ndarray
        The RV of each chunk in m/s, the center of its Gaussian fit, and its error.
    centers : np.ndarray
        The center wavelength of each chunk in microns: its line's observed wavelength for
        ``"lbl"``, else the middle of its wavelength range.
    ccf_2d : np.ndarray
        The negated CCF of each chunk, of shape ``(Nchunks, Nvel)``, which peaks at the RV.
    wl_lo, wl_hi : np.ndarray
        The lowest and highest wavelengths of each chunk's pixels in microns.
    n_good : np.ndarray
        The number of good pixels of each chunk.
    bis, bis_errs : np.ndarray
        The bisector inverse slope of each chunk's CCF in m/s and its error, NaN where it can't
        be measured.
    """
    w, s, e = wave_um, spec, spec_err

    vel_lo = vel_grid[0]
    vel_hi = vel_grid[-1]
    vel_center = 0.5 * (vel_lo + vel_hi)

    def _empty():
        z = np.array([], dtype=np.float64)
        return z, z, z, np.empty((0, len(vel_grid))), z, z, np.array([], dtype=np.int32), z, z

    good_pix = ~dq_bad_mask & np.isfinite(w) & np.isfinite(s) & np.isfinite(e)
    if np.sum(good_pix) < min_good_pixels:
        return _empty()

    # The wavelength range of the order's good pixels, leaving out ORDER_EDGE_PIXELS at each end. A
    # line that leaves it anywhere on the velocity grid runs off the detector and is dropped,
    # whatever chunk_mode is. When run_ccf_line_mask_for_fiber has already picked the lines
    # with filter_lines, this drops none of them unless the grid is centered more than
    # MAX_BERV_M_S from the star's systemic velocity.
    usable = good_pix.copy()
    usable[:ORDER_EDGE_PIXELS] = False
    usable[-ORDER_EDGE_PIXELS:] = False
    w_good_min, w_good_max = np.min(w[usable]), np.max(w[usable])
    mask_lines = drop_order_edge_lines(mask_lines, w_good_min, w_good_max, vel_lo, vel_hi, vel_bc, line_width_m_s)
    if len(mask_lines) == 0:
        return _empty()

    # The wavelength range and center of each chunk, in increasing wavelength
    w_min, w_max = np.nanmin(w), np.nanmax(w)
    if chunk_mode == "lbl":
        wl_lo_b, wl_hi_b, wl_ctr_b = build_line_mask_chunk_wavelength_intervals_line_by_line(w, mask_lines, vel_center, vel_bc)
    else:
        wl_lo_b = np.array([w_min])
        wl_hi_b = np.array([w_max])
        wl_ctr_b = 0.5 * (wl_lo_b + wl_hi_b)

    # The pixels and lines of each chunk, longest wavelength first. A chunk includes its upper
    # edge only if it is the last chunk of the order.
    chunks = []
    for k in reversed(range(len(wl_lo_b))):
        lam_lo, lam_hi, wl_center = wl_lo_b[k], wl_hi_b[k], wl_ctr_b[k]
        if k == len(wl_lo_b) - 1:
            in_chunk = good_pix & (w >= lam_lo) & (w <= lam_hi)
        else:
            in_chunk = good_pix & (w >= lam_lo) & (w < lam_hi)
        if chunk_mode == "lbl":
            # The band the line's center covers over the velocity grid: its predicted λ at the
            # grid center plus or minus the grid's half width
            band_half_width = wl_center * 0.5 * (vel_hi - vel_lo) / C_M_S
            band_lo = wl_center - band_half_width
            band_hi = wl_center + band_half_width
            if band_lo < w_good_min or band_hi > w_good_max:
                continue
            in_chunk &= (w >= band_lo) & (w <= band_hi)
        n_good = np.sum(in_chunk)
        if n_good < min_good_pixels:
            continue

        w_c = w[in_chunk]
        s_c = s[in_chunk]
        e_c = e[in_chunk]

        # The lines that can land in the chunk somewhere on the velocity grid
        mask_c = restrict_mask_to_chunk(mask_lines, w_c[0], w_c[-1], vel_lo, vel_hi, vel_bc)
        if len(mask_c) == 0:
            continue
        chunks.append((w_c, s_c, e_c, mask_c, wl_center, n_good))

    if not chunks:
        return _empty()

    n_chunk_valid = len(chunks)
    half_width = 0.5 * line_width_m_s / C_M_S
    if interp == "spline":
        # Every chunk's lines read one spline through the usable pixels of the order
        w_usable, s_usable, e_usable = w[usable], s[usable], e[usable]
        dq_usable = np.zeros(len(w_usable), dtype=np.int32)
        order_spline = cubic_spline_build(w_usable, s_usable)
        ccf_rows = np.full((n_chunk_valid, len(vel_grid)), np.nan, dtype=np.float64)
        ccf_err_rows = np.full((n_chunk_valid, len(vel_grid)), np.nan, dtype=np.float64)
        for i, (_, _, _, mask_c, _, _) in enumerate(chunks):
            line_lefts = mask_c.centers * (1.0 - half_width)
            line_rights = mask_c.centers * (1.0 + half_width)
            _, ccf_rows[i], ccf_err_rows[i] = compute_ccf_spline(
                w_usable,
                s_usable,
                e_usable,
                dq_usable,
                mask_c.centers,
                mask_c.weights,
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
            wave_2d[i, :len(w_c)] = w_c
            spec_2d[i, :len(w_c)] = s_c
            err_2d[i, :len(w_c)] = e_c
            n_line_arr[i] = len(mask_c)
            line_center_2d[i, :len(mask_c)] = mask_c.centers
            line_left_2d[i, :len(mask_c)] = mask_c.centers * (1.0 - half_width)
            line_right_2d[i, :len(mask_c)] = mask_c.centers * (1.0 + half_width)
            line_weight_2d[i, :len(mask_c)] = mask_c.weights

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

    # The mask CCF dips at the star's RV; negate it so the fit sees a peak
    y_fit = -ccf_rows

    # One Gaussian fit per chunk started at the grid center, with the RV error from the photon
    # statistics of the CCF and the Queloz BIS. The pixel width is the median over the chunk's pixels.
    rvs = np.full(n_chunk_valid, np.nan, dtype=np.float64)
    rv_errs = np.full(n_chunk_valid, np.nan, dtype=np.float64)
    bis = np.full(n_chunk_valid, np.nan, dtype=np.float64)
    bis_errs = np.full(n_chunk_valid, np.nan, dtype=np.float64)
    for i in range(n_chunk_valid):
        pix_size = median_pixel_dv_m_s(chunks[i][0])
        metrics = calc_ccf_metrics(
            vel_grid, y_fit[i], vel_center, ccf_err_rows[i], pix_size=pix_size, absorption=False, calc_bis=True,
        )
        rvs[i] = metrics.rv
        rv_errs[i] = metrics.rv_err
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
    return (
        rvs[keep],
        rv_errs[keep],
        centers[keep],
        y_fit[keep],
        wl_lo[keep],
        wl_hi[keep],
        n_good[keep],
        bis[keep],
        bis_errs[keep],
    )


def run_ccf_line_mask_for_fiber(
    spectrum: dict[int, dict[str, np.ndarray]],
    lines_by_order: dict[int, LineMask],
    vel_grid: np.ndarray,
    vel_bc: float,
    chunk_mode: str,
    line_width: float,
    interp: str,
    min_good_pixels: int,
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
        The uniform velocity grid of the CCF in m/s. Its center places the line-by-line chunks,
        seeds the Gaussian fits, and sets the observed line positions used for the chunk weights.
    vel_bc : float
        The barycentric velocity in m/s.
    chunk_mode : str
        How each order is cut into chunks: ``"lbl"`` gives one chunk per line and ``"order"`` one
        chunk per order.
    line_width : float
        The full width in m/s of every mask line, 0 for delta lines.
    interp : str
        How the spectrum is interpolated between pixels: ``"spline"``, ``"lanczos"`` or
        ``"linear"``.
    min_good_pixels : int
        The fewest good pixels a chunk needs for its CCF to be computed.
    max_cores : int or None, optional
        The most Numba threads used with ``"lanczos"`` and ``"linear"``. None lets
        :func:`~hispecdrp.utils.parallelization_utils.resolve_numba_threads` choose.

    Returns
    -------
    astropy.table.Table
        One row per chunk, with the ``RVCCF_FIB*`` columns RV, RV_ERR, WEIGHT, ORDER, WAVELENGTH,
        WL_LO, WL_HI, BIS, BIS_ERR, INLIER, CHUNK_ID, N_GOOD, V_MIN, V_MAX, V_STEP, N_VEL and CCF.
        WEIGHT is the summed mask weight of the lines in the chunk, WL_LO and WL_HI are the lowest
        and highest wavelengths of the chunk's pixels, and INLIER is 1 for every chunk.

    Raises
    ------
    ValueError
        If ``interp`` is not ``"spline"``, ``"lanczos"`` or ``"linear"``.
    """
    if interp not in ("spline", "lanczos", "linear"):
        raise ValueError(f"interp must be 'spline', 'lanczos' or 'linear', got {interp!r}.")

    # The center and step of the velocity grid
    vel_center = 0.5 * (vel_grid[0] + vel_grid[-1])
    vel_step = vel_grid[1] - vel_grid[0]

    rvs = []
    rv_errs = []
    weights = []
    orders = []
    wavelengths = []
    wavelengths_lo = []
    wavelengths_hi = []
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
            min_good_pixels=min_good_pixels,
            max_cores=max_cores,
        )
        order_rvs, order_errs, centers, ccf_2d, wl_lo, wl_hi, order_n_good, order_bis, order_bis_err = out

        # The weight of a chunk is the summed mask weight of its lines at the center velocity,
        # so a line has the same weight at every RV and signal-to-noise
        lines_obs = doppler_shift_wave(lines.centers, vel_center, vel_bc)
        for lo, hi in zip(wl_lo, wl_hi):
            in_chunk = (lines_obs >= lo) & (lines_obs <= hi)
            weights.append(np.sum(lines.weights[in_chunk]))

        rvs.extend(order_rvs)
        rv_errs.extend(order_errs)
        orders.extend([order] * len(order_rvs))
        wavelengths.extend(centers)
        wavelengths_lo.extend(wl_lo)
        wavelengths_hi.extend(wl_hi)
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
    bis = np.array(bis)
    bis_errs = np.array(bis_errs)
    inlier = np.ones(Nchunks, dtype=np.uint8)
    chunk_id = np.arange(Nchunks, dtype=np.int32)
    n_good = np.array(n_good, dtype=np.int32)
    vel_min = np.full(Nchunks, vel_grid[0])
    vel_max = np.full(Nchunks, vel_grid[-1])
    vel_steps = np.full(Nchunks, vel_step)
    n_vel = np.full(Nchunks, len(vel_grid), dtype=np.int32)

    logger.info("CCF line_mask: %d chunks in %d orders", Nchunks, len(spectrum))

    return Table({
        "RV": rvs,
        "RV_ERR": rv_errs,
        "WEIGHT": weights,
        "ORDER": orders,
        "WAVELENGTH": wavelengths,
        "WL_LO": wavelengths_lo,
        "WL_HI": wavelengths_hi,
        "BIS": bis,
        "BIS_ERR": bis_errs,
        "INLIER": inlier,
        "CHUNK_ID": chunk_id,
        "N_GOOD": n_good,
        "V_MIN": vel_min,
        "V_MAX": vel_max,
        "V_STEP": vel_steps,
        "N_VEL": n_vel,
        "CCF": ccf_col,
    })
