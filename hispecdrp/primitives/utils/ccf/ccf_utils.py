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
from ..lanczos import MAX_LANCZOS_ORDER, get_lanczos_weights, interpolate_lanczos
from .line_masks import ORDER_EDGE_PIXELS, LineMask, restrict_mask_to_chunk
from ....utils.parallelization_utils import (
    njit,
    numba_thread_scope,
    prange,
)
from ..spectral_utils import doppler_shift_wave
from ..cubic_spline import cubic_spline_build
from .ccf_spline import compute_ccf_spline


logger = logging.getLogger(__name__)

# =============================================================================
# Module constants (algorithm IDs, line-mask CCF defaults, coarse velocity grid)
# =============================================================================

# Stellar-RV :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`
# ``algorithm`` values that use mask-line CCF (see callers for membership tests).
STELLAR_RV_LINE_MASK_ALGORITHMS: frozenset[str] = frozenset({"line_mask"})

# Width (km/s) of the band of spectrum centered on each mask line when ``chunk_width_vel="LBL"``.
# Each line's chunk is its Voronoi cell between neighboring lines, cut down to this band.
LBL_BAND_WIDTH_VEL = 15.0


def drop_order_edge_lines(
    mask_lines: LineMask,
    w_good_min: float,
    w_good_max: float,
    v_min_m_s: float,
    v_max_m_s: float,
    vel_bc: float,
    line_width_m_s: float,
) -> LineMask:
    """
    Returns the lines of an order's mask that stay inside the order's usable wavelength range at
    every velocity of the CCF grid.

    A line is kept only if its full width, shifted to the lowest and to the highest velocity of the
    grid, lies within ``[w_good_min, w_good_max]``. A line that runs off the order somewhere on the
    grid would add to the CCF at some velocities and not at others, which puts a step in the CCF.
    This holds for every ``chunk_width_vel``.

    Parameters
    ----------
    mask_lines : LineMask
        The order's mask lines, with rest-frame centers in microns.
    w_good_min, w_good_max : float
        The usable wavelength range of the order in microns.
    v_min_m_s, v_max_m_s : float
        The lowest and highest velocities of the CCF grid in m/s.
    vel_bc : float
        The barycentric velocity in m/s; a line at velocity ``v`` is observed at
        ``center * (1 + v / c) / (1 + vel_bc / c)``.
    line_width_m_s : float
        The full width of each line in m/s (0 for delta lines).

    Returns
    -------
    LineMask
        The lines that stay inside the order.
    """
    half_width = 0.5 * line_width_m_s / C_M_S
    lowest = mask_lines.centers * (1.0 - half_width) * (1.0 + v_min_m_s / C_M_S) / (1.0 + vel_bc / C_M_S)
    highest = mask_lines.centers * (1.0 + half_width) * (1.0 + v_max_m_s / C_M_S) / (1.0 + vel_bc / C_M_S)
    return mask_lines[(lowest >= w_good_min) & (highest <= w_good_max)]

# Weight buffer length for :func:`~hispecdrp.primitives.utils.lanczos.get_lanczos_weights`.
_MAX_PIXEL_INTERP_STENCIL = 2 * MAX_LANCZOS_ORDER

from .ccf_fitting import calc_ccf_metrics

# Number of evenly spaced points at which :func:`_calc_mask_ccf_chunks_numba` reads the
# interpolated (Lanczos or linear) spectrum inside a tophat mask line; their mean is the line's flux.
TOPHAT_MASK_CCF_SEGMENT_SAMPLES = 8

# Fractional padding on the ``LBL`` band **full width** for line-mask line-window spectral
# pixels (symmetric about predicted observed line λ at ``ccf_input_velocity``).
LINE_MASK_LINE_WINDOW_SPEC_REL_PAD = 0.02


def _make_velocity_grid(v_min: float, v_max: float, v_step: float) -> np.ndarray:
    """
    Returns the uniform velocity grid of a CCF, from ``v_min`` to ``v_max`` in steps of ``v_step``.

    All three are in m/s. The grid includes ``v_max`` when the range is a whole number of steps.
    """
    return np.arange(v_min, v_max + v_step * 0.5, v_step, dtype=np.float64)


# =============================================================================
# Line-mask chunking: echelle spans, observed λ windows, mask restriction helpers
# =============================================================================


def get_order_chunk_count(w_min_um: float, w_max_um: float, chunk_width_vel: float | str) -> int:
    """
    Returns the number of equal-wavelength chunks that one echelle order is cut into.

    ``chunk_width_vel="order"`` makes the whole order one chunk. A number is the largest chunk
    width in km/s: the order's span in velocity, :math:`c\\,(\\lambda_{\\max}-\\lambda_{\\min})/\\bar\\lambda`,
    is divided by it and rounded up, so each chunk spans at most ``chunk_width_vel``. An order
    narrower than ``chunk_width_vel`` is one chunk.

    Used for mask-line CCF chunking (:func:`rv_per_chunks_line_mask`).
    ``chunk_width_vel="LBL"`` chunks by line instead, with
    :func:`build_line_mask_chunk_wavelength_intervals_line_by_line`, and is not accepted here.
    """
    if chunk_width_vel == "order":
        return 1
    if isinstance(chunk_width_vel, str):
        raise ValueError(
            f"get_order_chunk_count: chunk_width_vel must be 'order' or a number, got {chunk_width_vel!r}."
        )
    lam_mid = 0.5 * (float(w_min_um) + float(w_max_um))
    span_vel = C_M_S / 1000.0 * (float(w_max_um) - float(w_min_um)) / lam_mid
    width = float(chunk_width_vel)
    if not (math.isfinite(span_vel) and math.isfinite(width)):
        return 1
    if span_vel <= 0.0 or width <= 0.0:
        return 1
    if span_vel <= width:
        return 1
    return int(math.ceil(span_vel / width))


def line_mask_chunk_restrict_velocity_range_m_s(
    wl_lo_um: float,
    wl_hi_um: float,
    v_prior_m_s: float,
    v_span_lo: float,
    v_span_hi: float,
) -> tuple[float, float]:
    """
    Velocity bounds for :func:`~hispecdrp.primitives.utils.ccf.line_masks.restrict_mask_to_chunk` on one line-window chunk.

    Combines the pipeline prior ``v_prior_m_s`` (``ccf_input_velocity``) with the chunk
    wavelength span :math:`[\\lambda_{\\rm lo},\\lambda_{\\rm hi}]` via
    :math:`\\Delta v \\approx c\\,(\\lambda_{\\rm hi}-\\lambda_{\\rm lo})/\\bar\\lambda`,
    intersected with ``[v_span_lo, v_span_hi]`` (already the tightened coarse span when
    line-window mode is active).
    """
    lam_m = 0.5 * (float(wl_lo_um) + float(wl_hi_um))
    d_lam = float(wl_hi_um) - float(wl_lo_um)
    span = float(v_span_hi) - float(v_span_lo)
    floor_pad = max(500.0, 0.02 * span) if math.isfinite(span) and span > 0.0 else 500.0
    if lam_m > 0.0 and d_lam > 0.0 and math.isfinite(lam_m) and math.isfinite(d_lam):
        dv = C_M_S * d_lam / lam_m
        pad = max(floor_pad, 2.0 * dv) if math.isfinite(dv) else floor_pad
    else:
        pad = floor_pad
    v_lo = max(float(v_span_lo), float(v_prior_m_s) - pad)
    v_hi = min(float(v_span_hi), float(v_prior_m_s) + pad)
    if not math.isfinite(v_lo) or not math.isfinite(v_hi) or v_hi <= v_lo:
        return float(v_span_lo), float(v_span_hi)
    return float(v_lo), float(v_hi)


def mask_line_window_spectrum_band_um(
    wl_center_um: float,
    band_width_vel: float,
    w_min_um: float,
    w_max_um: float,
    rel_pad: float | None = None,
) -> tuple[float, float]:
    """
    Returns the observed-frame interval (µm) of spectrum pixels used for one line in line-by-line chunking.

    The band is centered on ``wl_center_um`` (the predicted observed mask-line λ at the chunking
    velocity). Its total width is ``band_width_vel`` (km/s) times ``(1 + rel_pad)``, converted
    to µm at ``wl_center_um``, and it is clipped to the echelle pixel support
    ``[w_min_um, w_max_um]``.
    """
    wc = float(wl_center_um)
    wsz = wc * float(band_width_vel) / (C_M_S / 1000.0)
    if not math.isfinite(wsz) or wsz <= 0.0:
        raise ValueError("mask_line_window_spectrum_band_um: band_width_vel must be finite and > 0")
    rp = float(rel_pad) if rel_pad is not None else float(LINE_MASK_LINE_WINDOW_SPEC_REL_PAD)
    if not math.isfinite(rp) or rp < 0.0:
        rp = 0.0
    half = 0.5 * wsz * (1.0 + rp)
    w0 = float(w_min_um)
    w1 = float(w_max_um)
    lo = max(w0, wc - half)
    hi = min(w1, wc + half)
    if hi <= lo:
        return wc, wc
    return float(lo), float(hi)


def build_line_mask_chunk_wavelength_intervals_line_by_line(
    wave_um: np.ndarray,
    mask_lines: LineMask,
    v_center_m_s: float,
    vel_bc: float,
    min_good_pixels: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build observed-wavelength chunks with **one mask line per chunk** (Voronoi cells in λ).

    Mask rest wavelengths are mapped to the observed frame at ``v_center_m_s``, as
    ``center * (1 + v_center_m_s / c) / (1 + vel_bc / c)``. Distinct observed positions are sorted; each line
    defines one chunk whose wavelength **window** is the **largest** interval that (i) contains that
    predicted line λ, (ii) does not overlap neighboring chunks, and (iii) stays inside the pixel
    wavelength support ``[w_min, w_max]`` of ``wave_um``. Neighbor boundaries are **midpoints**
    between adjacent predicted line wavelengths (1-D Voronoi cells). Spectrum outside the union of
    chunks is not analyzed.

    Chunk **center** wavelengths are each line’s predicted observed λ.

    The **interval** ``[wl_lo_um, wl_hi_um]`` is a 1-D Voronoi cell between neighbor lines (midpoint
    boundaries). It is **not** generally symmetric about the line’s predicted λ unless neighbor
    spacings happen to match.

    Parameters
    ----------
    wave_um
        1-D wavelength samples (µm) for the order.
    mask_lines
        Mask lines for the run.
    v_center_m_s
        Typically ``ccf_input_velocity`` (m/s).
    vel_bc
        Barycentric velocity (m/s) for the Doppler mapping.
    min_good_pixels
        Reserved for future filtering when a chunk would contain too few spectral samples.

    Returns
    -------
    wl_lo_um, wl_hi_um, chunk_center_wavelength_um : np.ndarray
        Per-chunk bounds (µm) and chunk-center wavelengths (µm).
        Chunk wavelength half-open convention in :func:`rv_per_chunks_line_mask` matches the last
        chunk inclusive on the right.
    """
    _ = int(min_good_pixels)  # reserved for future pixel-count-based merging of tiny chunks
    w = np.asarray(wave_um, dtype=np.float64).ravel()
    w_min, w_max = float(np.nanmin(w)), float(np.nanmax(w))
    if not np.isfinite(w_min) or not np.isfinite(w_max) or w_max <= w_min:
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )

    lam_r = mask_lines.centers
    wt = mask_lines.weights
    if lam_r.size == 0:
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )

    lam_obs = doppler_shift_wave(lam_r, v_center_m_s, vel_bc)
    ok = np.isfinite(lam_obs) & np.isfinite(wt) & (wt > 0.0)
    ok &=(lam_obs >= w_min) & (lam_obs <= w_max)
    lam_sel = lam_obs[ok]
    if lam_sel.size == 0:
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )

    # Merge lines that Doppler-map to the same observed wavelength (within tight rtol).
    lam_sorted = np.sort(lam_sel)
    if lam_sorted.size >= 2:
        sep = np.maximum(np.abs(np.diff(lam_sorted)), np.finfo(np.float64).tiny)
        rel = sep / np.maximum(np.abs(0.5 * (lam_sorted[1:] + lam_sorted[:-1])), 1e-15)
        keep = np.ones(lam_sorted.size, dtype=bool)
        keep[1:] &= rel > 1e-9
        lam_u = lam_sorted[keep]
    else:
        lam_u = lam_sorted

    n_line = int(lam_u.size)
    n_per = 1

    wl_lo_list: list[float] = []
    wl_hi_list: list[float] = []
    ctr_list: list[float] = []

    for i0 in range(0, n_line, n_per):
        i1 = min(n_line, i0 + n_per)
        group = lam_u[i0:i1]
        lam_first = float(group[0])
        lam_last = float(group[-1])
        if i0 == 0:
            lo = w_min
        else:
            lo = 0.5 * (float(lam_u[i0 - 1]) + lam_first)
        if i1 >= n_line:
            hi = w_max
        else:
            hi = 0.5 * (lam_last + float(lam_u[i1]))
        lo = max(lo, w_min)
        hi = min(hi, w_max)
        if hi > lo:
            wl_lo_list.append(lo)
            wl_hi_list.append(hi)
            # Barycenter of predicted observed λ in the group (single line → that line’s λ).
            ctr_list.append(float(np.mean(group)))

    return (
        np.asarray(wl_lo_list, dtype=np.float64),
        np.asarray(wl_hi_list, dtype=np.float64),
        np.asarray(ctr_list, dtype=np.float64),
    )


def median_pixel_dv_m_s(wave_um: np.ndarray) -> float:
    """Median detector-pixel velocity width (m/s) from a 1-D wavelength row."""
    w = np.asarray(wave_um, dtype=np.float64).ravel()
    m = np.isfinite(w) & (w > 0.0)
    if int(np.count_nonzero(m)) < 2:
        return float("nan")
    ww = w[m]
    dw = float(np.median(np.abs(np.diff(ww))))
    w0 = float(np.median(ww))
    if not (dw > 0.0 and w0 > 0.0 and math.isfinite(dw) and math.isfinite(w0)):
        return float("nan")
    return float(C_M_S * dw / w0)


# =============================================================================
# Mask-shift line CCF (LineMask)
# =============================================================================

@njit(cache=True, parallel=True)
def _calc_mask_ccf_chunks_numba(
    wave_2d: np.ndarray,
    s_use_2d: np.ndarray,
    e_use_2d: np.ndarray,
    sn_2d: np.ndarray,
    n_pix_arr: np.ndarray,
    vel_grid: np.ndarray,
    vel_bc: float,
    line_lambda_rest_2d: np.ndarray,
    line_left_rest_2d: np.ndarray,
    line_right_rest_2d: np.ndarray,
    line_w_2d: np.ndarray,
    n_line_arr: np.ndarray,
    compute_line_std: bool,
    pixel_interp_order: int,
    tophat_segment_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Chunk-batched mask CCF(v) with parallelism over chunks.

    **Delta-line model:** each mask line is a rest wavelength :math:`\\lambda_{\\rm rest}`.
    At trial velocity :math:`v`, the observed wavelength is
    :math:`\\lambda_{\\rm obs} = \\lambda_{\\rm rest}\\,(1+v/c)/(1+v_{\\rm bc}/c)`.

    **Tophat segment model (finite width):** each mask entry has rest edges
    :math:`[\\lambda_{\\rm lo},\\lambda_{\\rm hi}]`. At trial velocity the observed segment is
    shifted by the same factor as above. The segment’s contribution is approximated by
    averaging :math:`F\\cdot\\mathrm{SN}` over ``tophat_segment_samples`` uniformly spaced
    points inside the shifted segment.

    For each velocity, let :math:`x_j = F_j\\,\\mathrm{SN}_j` at each contributing line
    (interpolated on pixel centers). Accumulate :math:`\\sum_j w_j x_j` and
    :math:`\\sum_j w_j x_j^2` over lines whose shifted :math:`\\lambda_{\\rm obs}` lies in
    the chunk with finite :math:`F` and :math:`\\mathrm{SN}`. The CCF is the weighted
    mean :math:`\\mathrm{CCF}(v)=\\sum_j w_j x_j\\,/\\,\\sum_j w_j`.

    **Flux errors:** ``e_use_2d`` holds per-pixel flux :math:`\\sigma` on the chunk grid.
    The mask statistic is linear in pixel values
    :math:`G_m` (Lanczos / linear interpolation of flux per line, :math:`\\mathrm{SN}_j` treated as
    exact on the stencil):
    :math:`C = \\sum_m c_m G_m` with
    :math:`c_m = \\sum_j (w_j/W)\\,\\mathrm{SN}_j\\,L^{(j)}_{m}` where :math:`W=\\sum_j w_j`
    and :math:`L^{(j)}_{m}` is the interpolator weight of pixel :math:`m` for line :math:`j`
    (zero outside that line's stencil). Under independent pixel noise,
    :math:`\\sigma_{\\mathrm{meas}}^2 = \\sum_m c_m^2 \\sigma_m^2`. This **co-adds** lines
    that share stencil pixels and replaces the earlier :math:`\\sum_j w_j^2\\mathrm{Var}(F_j)/W^2`
    independent-line sum, which **inflated** :math:`\\sigma_{\\mathrm{meas}}` when many lines
    reused the same pixels.

    The **systematic / excess line-to-line** component is the usual weighted dispersion
    of :math:`x_j` about :math:`C`:

    .. math::

        \\sigma_{\\mathrm{line}}^2 = \\max\\left(0,\\;
          \\frac{\\sum_j w_j x_j^2}{\\sum_j w_j} - C^2\\right)\\,.

    When ``compute_line_std`` is True, the second output is the **flux-propagated**
    measurement uncertainty :math:`\\sigma_{\\mathrm{meas}}` (independent pixel
    noise through the interpolator stencil). A line-to-line flux scatter
    :math:`\\sigma_{\\mathrm{line}}` is still accumulated internally but is **not**
    added in quadrature: that term is a depth-dispersion floor, not jitter on the
    CCF centroid, and would freeze :math:`\\sigma_\\mu` at the LSF width even at
    infinite S/N.

    The third output stores the same :math:`\\sigma_{\\mathrm{meas}}` (``nan`` when
    unavailable).

    ``wave_2d`` holds the wavelengths of each chunk's pixels in increasing order. Input arrays are
    padded to fixed widths; ``n_pix_arr`` and ``n_line_arr`` give valid lengths for each chunk row.
    """
    n_chunk = wave_2d.shape[0]
    n_v = vel_grid.shape[0]
    n_line_pad = line_lambda_rest_2d.shape[1]
    out_ccf = np.full((n_chunk, n_v), np.nan, dtype=np.float64)
    if compute_line_std:
        out_std = np.full((n_chunk, n_v), np.nan, dtype=np.float64)
        out_sigma_flux = np.full((n_chunk, n_v), np.nan, dtype=np.float64)
    else:
        out_std = np.empty((0, 0), dtype=np.float64)
        out_sigma_flux = np.empty((0, 0), dtype=np.float64)
    zb1 = 1.0 + vel_bc / C_M_S

    for ic in prange(n_chunk):
        n_pix = int(n_pix_arr[ic])
        n_ln = int(n_line_arr[ic])
        if n_pix <= 0 or n_ln <= 0:
            continue
        # The pixels' wavelengths, in increasing order.
        centers = wave_2d[ic, :n_pix]
        chunk_lo = centers[0]
        chunk_hi = centers[n_pix - 1]
        lag_L_buf = np.empty(_MAX_PIXEL_INTERP_STENCIL, dtype=np.float64)
        coef_pix = np.zeros(n_pix, dtype=np.float64)
        n_samp = int(tophat_segment_samples)
        if n_samp < 1:
            n_samp = 1
        for i_v in range(n_v):
            sh = (1.0 + vel_grid[i_v] / C_M_S) / zb1
            total = 0.0
            w_sum = 0.0
            sum_wx2 = 0.0
            for j in range(n_ln):
                lam_rest = line_lambda_rest_2d[ic, j]
                if not np.isfinite(lam_rest) or lam_rest <= 0.0:
                    continue
                wj = line_w_2d[ic, j]
                if not np.isfinite(wj) or wj <= 0.0:
                    continue

                lam_lo_r = line_left_rest_2d[ic, j]
                lam_hi_r = line_right_rest_2d[ic, j]
                finite_edges = (
                    np.isfinite(lam_lo_r)
                    and np.isfinite(lam_hi_r)
                    and lam_hi_r >= lam_lo_r
                    and lam_lo_r > 0.0
                )
                if finite_edges and lam_hi_r > lam_lo_r:
                    # Finite-width tophat segment: average samples across the segment.
                    lam_lo = lam_lo_r * sh
                    lam_hi = lam_hi_r * sh
                    if lam_hi < chunk_lo or lam_lo > chunk_hi:
                        continue
                    # Clamp to chunk support to avoid sampling outside pixels.
                    if lam_lo < chunk_lo:
                        lam_lo = chunk_lo
                    if lam_hi > chunk_hi:
                        lam_hi = chunk_hi
                    if lam_hi <= lam_lo:
                        continue
                    acc = 0.0
                    n_ok = 0
                    for t0 in range(n_samp):
                        frac = (t0 + 0.5) / float(n_samp)
                        lam0 = lam_lo + frac * (lam_hi - lam_lo)
                        fv = interpolate_lanczos(
                            lam0, centers, s_use_2d[ic, :], n_pix, pixel_interp_order
                        )
                        snv = interpolate_lanczos(
                            lam0, centers, sn_2d[ic, :], n_pix, pixel_interp_order
                        )
                        if not (np.isfinite(fv) and np.isfinite(snv)):
                            continue
                        acc += fv * snv
                        n_ok += 1
                    if n_ok <= 0:
                        continue
                    xj = acc / float(n_ok)
                else:
                    # Zero-width line (delta): sample at the shifted center.
                    lam0 = lam_rest * sh
                    if lam0 < chunk_lo or lam0 > chunk_hi:
                        continue
                    fv = interpolate_lanczos(
                        lam0, centers, s_use_2d[ic, :], n_pix, pixel_interp_order
                    )
                    snv = interpolate_lanczos(
                        lam0, centers, sn_2d[ic, :], n_pix, pixel_interp_order
                    )
                    if not (np.isfinite(fv) and np.isfinite(snv)):
                        continue
                    xj = fv * snv
                partial = wj * xj
                total += partial
                w_sum += wj
                sum_wx2 += wj * xj * xj
            if w_sum > 0.0:
                inv_w = 1.0 / w_sum
                ccf = total * inv_w
                out_ccf[ic, i_v] = ccf
                if compute_line_std:
                    mean_x2 = sum_wx2 * inv_w
                    var_line = mean_x2 - ccf * ccf
                    if var_line < 0.0:
                        var_line = 0.0
                    sig_line = math.sqrt(var_line)
                    for mm in range(n_pix):
                        coef_pix[mm] = 0.0
                    for j in range(n_ln):
                        lam_rest = line_lambda_rest_2d[ic, j]
                        if not np.isfinite(lam_rest) or lam_rest <= 0.0:
                            continue
                        wj = line_w_2d[ic, j]
                        if not np.isfinite(wj) or wj <= 0.0:
                            continue

                        lam_lo_r = line_left_rest_2d[ic, j]
                        lam_hi_r = line_right_rest_2d[ic, j]
                        finite_edges = (
                            np.isfinite(lam_lo_r)
                            and np.isfinite(lam_hi_r)
                            and lam_hi_r >= lam_lo_r
                            and lam_lo_r > 0.0
                        )
                        if finite_edges and lam_hi_r > lam_lo_r:
                            lam_lo = lam_lo_r * sh
                            lam_hi = lam_hi_r * sh
                            if lam_hi < chunk_lo or lam_lo > chunk_hi:
                                continue
                            if lam_lo < chunk_lo:
                                lam_lo = chunk_lo
                            if lam_hi > chunk_hi:
                                lam_hi = chunk_hi
                            if lam_hi <= lam_lo:
                                continue
                            # Average coefficient contributions across segment samples.
                            for t0 in range(n_samp):
                                frac = (t0 + 0.5) / float(n_samp)
                                lam0 = lam_lo + frac * (lam_hi - lam_lo)
                                s_l, k_l = get_lanczos_weights(
                                    lam0,
                                    centers,
                                    n_pix,
                                    pixel_interp_order,
                                    lag_L_buf,
                                )
                                if s_l < 0 or k_l <= 0:
                                    continue
                                snv = interpolate_lanczos(
                                    lam0, centers, sn_2d[ic, :], n_pix, pixel_interp_order
                                )
                                if not np.isfinite(snv):
                                    continue
                                pref = (wj * inv_w * snv) / float(n_samp)
                                for t in range(k_l):
                                    coef_pix[s_l + t] += pref * lag_L_buf[t]
                        else:
                            lam0 = lam_rest * sh
                            if lam0 < chunk_lo or lam0 > chunk_hi:
                                continue
                            s_l, k_l = get_lanczos_weights(
                                lam0,
                                centers,
                                n_pix,
                                pixel_interp_order,
                                lag_L_buf,
                            )
                            if s_l < 0 or k_l <= 0:
                                continue
                            snv = interpolate_lanczos(
                                lam0, centers, sn_2d[ic, :], n_pix, pixel_interp_order
                            )
                            if not np.isfinite(snv):
                                continue
                            pref = wj * inv_w * snv
                            for t in range(k_l):
                                coef_pix[s_l + t] += pref * lag_L_buf[t]
                    sig_meas_sq = 0.0
                    for m in range(n_pix):
                        cm = float(coef_pix[m])
                        if cm != 0.0:
                            em = float(e_use_2d[ic, m])
                            if np.isfinite(em) and em > 0.0:
                                sig_meas_sq += cm * cm * em * em
                    sig_meas = math.sqrt(sig_meas_sq)
                    out_sigma_flux[ic, i_v] = sig_meas
                    # Centroid weights use pixel-propagated σ only (not σ_line).
                    out_std[ic, i_v] = sig_meas
            else:
                out_ccf[ic, i_v] = np.nan
                if compute_line_std:
                    out_sigma_flux[ic, i_v] = np.nan
                    out_std[ic, i_v] = np.nan
    return out_ccf, out_std, out_sigma_flux


def rv_per_chunks_line_mask(
    wave_um: np.ndarray,
    spec: np.ndarray,
    spec_err: np.ndarray,
    dq_bad_mask: np.ndarray,
    mask_lines: LineMask,
    chunk_width_vel: float | str,
    vel_grid: np.ndarray,
    vel_bc: float = 0.0,
    max_cores: int | None = None,
    return_ccf: bool = False,
    min_good_pixels: int = 10,
    interp: str = "lanczos",
    line_mask_line_chunk_v_center_m_s: float | None = None,
    gaussian_seed_mean_m_s: float | None = None,
    line_width_m_s: float = 0.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
]:
    """
    Compute per-chunk RVs and optional CCF stacks for one echelle order.

    By default splits the order into equal-wavelength bins (count from
    :func:`get_order_chunk_count` given the order and ``chunk_width_vel``). Chunks on an echelle
    row are iterated **longest λ first** (descending chunk-center wavelength, red → blue along
    the row), so downstream ``RVCCF`` rows and mask-overlay segments follow the same ordering
    as ascending echelle order in the exposure.

    The CCF of each chunk is computed in one of two ways, set by ``interp``. With
    ``"lanczos"`` or ``"linear"``, the chunk's pixels are read with Lanczos-3 or linear
    interpolation, all chunks in one Numba batch (:func:`_calc_mask_ccf_chunks_numba`). With
    ``"spline"``, one cubic spline is built through the usable pixels of the order (its good
    pixels, without ``ORDER_EDGE_PIXELS`` at each end), and every chunk's lines read that spline
    (:func:`~hispecdrp.primitives.utils.ccf.ccf_spline.compute_ccf_spline`), with the line set
    frozen at the seed velocity.

    Each chunk's CCF is negated, so the line is a peak, and fitted once with an unweighted
    Gaussian started at the seed velocity, by
    :func:`~hispecdrp.primitives.utils.ccf.ccf_fitting.calc_ccf_metrics`. Its error comes from
    the photon statistics of the CCF with the oversampling correction, and is zero for a
    noiseless spectrum. A chunk whose fit fails is dropped. Returns flattened lists of chunk
    centers and RVs.

    ``ccf_2d`` is the weight-normalized mask CCF used for RV extraction and stacking;
    ``ccf_preview_2d`` holds the same rows before the per-chunk sign flip applied for
    ``ccf_2d`` (both match the physical weighted CCF up to that convention).

    Parameters
    ----------
    wave_um, spec, spec_err : np.ndarray
        Wavelength (µm), flux, and error; same length. Detector order may decrease
        in λ (HDF WAVE); each chunk is sorted to increasing λ before interpolation.
    dq_bad_mask : np.ndarray
        True where pixel should be excluded (e.g. DO_NOT_USE).
    mask_lines : LineMask
        The lines of this order (see :meth:`~hispecdrp.primitives.utils.ccf.line_masks.LineMask.get_order_lines`);
        restricted per chunk via :func:`~hispecdrp.primitives.utils.ccf.line_masks.restrict_mask_to_chunk`.
    chunk_width_vel : float or str
        How the order is chunked. ``"LBL"`` gives one chunk per mask line (requires finite
        ``line_mask_line_chunk_v_center_m_s``): the line's Voronoi cell cut down to a band of
        :data:`LBL_BAND_WIDTH_VEL` about the line's predicted λ. ``"order"`` gives one chunk
        for the whole order. A number is the largest chunk width in km/s.
    vel_grid : np.ndarray
        The uniform velocity grid of the CCF in m/s, from :func:`_make_velocity_grid`. Its span
        also sets which mask lines each chunk uses
        (:func:`~hispecdrp.primitives.utils.ccf.line_masks.restrict_mask_to_chunk`).
    vel_bc : float, optional
        Barycentric velocity (m/s) passed to the CCF shift.
    max_cores : int or None, optional
        Numba thread count cap for chunk-parallel CCF evaluation
        (:func:`~hispecdrp.utils.parallelization_utils.numba_thread_scope` around
        :func:`_calc_mask_ccf_chunks_numba`).
    return_ccf : bool, optional
        If True, also return mean CCF rows per chunk (stacked for preview).
    min_good_pixels : int, optional
        Minimum unmasked finite pixels required per chunk.
    interp : str, optional
        How the spectrum is read at the Doppler-shifted lines: ``"lanczos"`` (Lanczos-3, the
        default), ``"linear"`` or ``"spline"``.
    line_mask_line_chunk_v_center_m_s : float or None, optional
        Observed-frame line-window center (m s⁻¹) for line-by-line chunking; also
        preferred Gaussian-fit seed when set.
    gaussian_seed_mean_m_s : float or None, optional
        Optional Gaussian-fit seed (m s⁻¹) when
        ``line_mask_line_chunk_v_center_m_s`` is unset (e.g. the center of the velocity grid).
    line_width_m_s : float, optional
        The full width in m/s of every mask line, centered on the line. ``0`` makes every
        line a delta function.

    Returns
    -------
    rvs : np.ndarray
        The per-chunk RV in m/s, the center of the Gaussian fit.
    rv_errs : np.ndarray
        The per-chunk RV error in m/s, from the photon statistics of the CCF.
    centers : np.ndarray
        Chunk center wavelength (µm).
    vel_grid : np.ndarray
        Velocity grid used for the CCF.
    ccf_2d : np.ndarray or None
        If ``return_ccf``, shape ``(n_chunks, n_v)`` of weight-normalized CCF rows,
        **sign-flipped** per chunk to match the stored absorption-peak convention; used for
        RVCCF supplements and chunk-level diagnostics. Else ``None``.
    wl_lo, wl_hi : np.ndarray
        Per-chunk wavelength bounds (µm), same length as ``rvs``.
    n_good : np.ndarray
        Per-chunk count of good pixels used in the mask CCF.
    ccf_line_std_2d : np.ndarray or None
        If ``return_ccf``, shape ``(n_chunks, n_v)``: per-velocity **flux-error–propagated**
        interpolator uncertainty :math:`\\sigma_{\\mathrm{meas}}` (see
        :func:`_calc_mask_ccf_chunks_numba`). Line-to-line flux scatter is not included.
        Not flipped with the CCF row; use as a symmetric band around ``ccf_preview_2d``.
        If ``return_ccf`` is False, ``None``.
    ccf_preview_2d : np.ndarray or None
        If ``return_ccf``, same shape as ``ccf_2d``: **weight-normalized** mask CCF
        (matching :func:`_calc_mask_ccf_chunks_numba`) **before** the per-chunk sign flip
        applied for ``ccf_2d``. Else ``None``.
    """
    w = np.asarray(wave_um, dtype=np.float64).ravel()
    s = np.asarray(spec, dtype=np.float64).ravel()
    e = np.asarray(spec_err, dtype=np.float64).ravel()
    d = np.asarray(dq_bad_mask, dtype=bool).ravel()

    def _empty(vel_grid: np.ndarray):
        z = np.array([], dtype=np.float64)
        zi = np.array([], dtype=np.int32)
        if not return_ccf:
            return (z, z, z, vel_grid, None, z, z, zi, None, None, z, z)
        ccf_out = np.empty((0, len(vel_grid)), dtype=np.float64)
        std_out = np.empty((0, len(vel_grid)), dtype=np.float64)
        return (z, z, z, vel_grid, ccf_out, z, z, zi, std_out, ccf_out, z, z)

    vel_grid = np.asarray(vel_grid, dtype=np.float64).ravel()
    vr_lo = float(vel_grid[0])
    vr_hi = float(vel_grid[-1])

    good_pix = ~d & np.isfinite(w) & np.isfinite(s) & np.isfinite(e)
    if np.sum(good_pix) < min_good_pixels:
        return _empty(vel_grid)

    w_min, w_max = float(np.nanmin(w)), float(np.nanmax(w))
    if not np.isfinite(w_min) or not np.isfinite(w_max) or w_max <= w_min:
        return _empty(vel_grid)

    span_um = float(w_max - w_min)
    # The wavelength range of the order's good pixels, leaving out ORDER_EDGE_PIXELS at each end. A
    # line that leaves it anywhere on the velocity grid runs off the detector and is dropped,
    # whatever chunk_width_vel is. When run_ccf_line_mask_for_fiber has already picked the lines
    # with filter_lines, this drops none of them unless the grid is centered more than
    # MAX_BERV_M_S from the star's systemic velocity.
    usable = good_pix.copy()
    usable[:ORDER_EDGE_PIXELS] = False
    usable[-ORDER_EDGE_PIXELS:] = False
    w_good_min, w_good_max = float(np.min(w[usable])), float(np.max(w[usable]))
    mask_lines = drop_order_edge_lines(
        mask_lines, w_good_min, w_good_max, float(vel_grid[0]), float(vel_grid[-1]), vel_bc, float(line_width_m_s),
    )
    if len(mask_lines) == 0:
        return _empty(vel_grid)
    use_line_chunks = chunk_width_vel == "lbl"
    # Wavelength tolerance for treating a chunk's upper bound as the echelle-row edge (inclusive).
    _w_edge_eps = max(1e-15, abs(float(w_max)) * 1e-12)
    if use_line_chunks:
        if line_mask_line_chunk_v_center_m_s is None or not math.isfinite(
            float(line_mask_line_chunk_v_center_m_s)
        ):
            raise ValueError(
                "rv_per_chunks_line_mask: chunk_width_vel='LBL' requires finite "
                "line_mask_line_chunk_v_center_m_s (e.g. ccf_input_velocity in m/s)."
            )
        wl_lo_b, wl_hi_b, wl_ctr_b = build_line_mask_chunk_wavelength_intervals_line_by_line(
            w,
            mask_lines,
            v_center_m_s=float(line_mask_line_chunk_v_center_m_s),
            vel_bc=vel_bc,
            min_good_pixels=int(min_good_pixels),
        )
        n_chunk = int(len(wl_lo_b))
        chunk_iter_fwd: list[tuple[float, float, float, bool]] = [
            (
                float(wl_lo_b[k]),
                float(wl_hi_b[k]),
                float(wl_ctr_b[k]),
                float(wl_hi_b[k]) >= float(w_max) - _w_edge_eps,
            )
            for k in range(n_chunk)
        ]
        chunk_iter = list(reversed(chunk_iter_fwd))
    else:
        n_chunk = get_order_chunk_count(w_min, w_max, chunk_width_vel)
        chunk_iter_fwd = [
            (
                w_min + k * span_um / n_chunk,
                w_min + (k + 1) * span_um / n_chunk,
                0.5
                * (
                    w_min + k * span_um / n_chunk
                    + w_min + (k + 1) * span_um / n_chunk
                ),
                (w_min + (k + 1) * span_um / n_chunk) >= float(w_max) - _w_edge_eps,
            )
            for k in range(n_chunk)
        ]
        chunk_iter = list(reversed(chunk_iter_fwd))

    all_rvs: list[float] = []
    all_rv_errs: list[float] = []
    all_centers: list[float] = []
    all_wl_lo: list[float] = []
    all_wl_hi: list[float] = []
    all_n_good_out: list[int] = []
    all_ccf_rows: list[np.ndarray] = []
    all_ccf_preview_rows: list[np.ndarray] = []
    all_ccf_std_rows: list[np.ndarray] = []
    chunk_payloads: list[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
            float,
            float,
            int,
        ]
    ] = []

    for lam_lo, lam_hi, wl_center, right_closed in chunk_iter:
        if right_closed:
            in_voronoi = (w >= lam_lo) & (w <= lam_hi) & np.isfinite(s) & np.isfinite(e) & (~d)
        else:
            in_voronoi = (w >= lam_lo) & (w < lam_hi) & np.isfinite(s) & np.isfinite(e) & (~d)
        band_lo = float(lam_lo)
        band_hi = float(lam_hi)
        v_span_lo_um = float(lam_lo)
        v_span_hi_um = float(lam_hi)
        if use_line_chunks:
            band_lo, band_hi = mask_line_window_spectrum_band_um(
                float(wl_center),
                LBL_BAND_WIDTH_VEL,
                -np.inf,
                np.inf,
            )
            if band_lo < w_good_min or band_hi > w_good_max:
                continue
            in_band = (w >= band_lo) & (w <= band_hi) & np.isfinite(s) & np.isfinite(e) & (~d)
            in_chunk = in_voronoi & in_band
            if int(np.sum(in_chunk)) < int(min_good_pixels):
                in_chunk = in_voronoi
                v_span_lo_um, v_span_hi_um = float(lam_lo), float(lam_hi)
            else:
                v_span_lo_um, v_span_hi_um = float(band_lo), float(band_hi)
        else:
            in_chunk = in_voronoi

        if int(np.sum(in_chunk)) < min_good_pixels:
            continue

        w_c = w[in_chunk]
        s_c = s[in_chunk]
        e_c = e[in_chunk]
        # ``interpolate_lanczos`` requires increasing λ.
        # Native HDF WAVE often decreases along detector rows.
        order_w = np.argsort(w_c, kind="mergesort")
        w_c = w_c[order_w]
        s_c = s_c[order_w]
        e_c = e_c[order_w]

        # Restrict mask lines so we don't waste time on lines that cannot land in this
        # chunk for any trial velocity in the search range.
        if use_line_chunks:
            v_r_lo, v_r_hi = line_mask_chunk_restrict_velocity_range_m_s(
                v_span_lo_um,
                v_span_hi_um,
                v_prior_m_s=float(line_mask_line_chunk_v_center_m_s),
                v_span_lo=vr_lo,
                v_span_hi=vr_hi,
            )
        else:
            v_r_lo, v_r_hi = vr_lo, vr_hi
        mask_c = restrict_mask_to_chunk(
            mask_lines,
            float(np.nanmin(w_c)),
            float(np.nanmax(w_c)),
            v_min_m_s=v_r_lo,
            v_max_m_s=v_r_hi,
            vel_bc=vel_bc,
        )
        if len(mask_c) == 0:
            continue

        finite = np.isfinite(s_c) & np.isfinite(e_c)
        if int(np.sum(finite)) < min_good_pixels:
            continue
        s_use = np.where(finite, s_c, 0.0).astype(np.float64)
        sn = np.where(finite, 1.0, 0.0).astype(np.float64)
        e_use = np.where(finite, e_c, 0.0).astype(np.float64)
        w_lo_out = float(np.nanmin(w_c))
        w_hi_out = float(np.nanmax(w_c))
        chunk_payloads.append(
            (
                w_c,
                s_use,
                sn,
                e_use,
                mask_c.centers,
                mask_c.centers * (1.0 - 0.5 * line_width_m_s / C_M_S),
                mask_c.centers * (1.0 + 0.5 * line_width_m_s / C_M_S),
                mask_c.weights,
                w_lo_out,
                w_hi_out,
                float(wl_center),
                int(np.sum(in_chunk)),
            )
        )

    if not chunk_payloads:
        return _empty(vel_grid)

    vg_cc = np.ascontiguousarray(np.asarray(vel_grid, dtype=np.float64).ravel(), dtype=np.float64)
    if (
        line_mask_line_chunk_v_center_m_s is not None
        and math.isfinite(float(line_mask_line_chunk_v_center_m_s))
    ):
        v_seed = float(line_mask_line_chunk_v_center_m_s)
    elif (
        gaussian_seed_mean_m_s is not None
        and math.isfinite(float(gaussian_seed_mean_m_s))
    ):
        v_seed = float(gaussian_seed_mean_m_s)
    else:
        v_seed = None

    n_chunk_valid = len(chunk_payloads)
    centers = np.array([t[10] for t in chunk_payloads], dtype=np.float64)
    n_good_arr = np.array([t[11] for t in chunk_payloads], dtype=np.int64)
    wl_lo_arr = np.array([t[8] for t in chunk_payloads], dtype=np.float64)
    wl_hi_arr = np.array([t[9] for t in chunk_payloads], dtype=np.float64)

    if interp == "spline":
        # Every chunk's lines read one spline through the usable pixels of the order
        w_usable, s_usable, e_usable = w[usable], s[usable], e[usable]
        dq_usable = np.zeros(len(w_usable), dtype=np.int32)
        order_spline = cubic_spline_build(w_usable, s_usable)
        ccf_rows = np.full((n_chunk_valid, len(vel_grid)), np.nan, dtype=np.float64)
        ccf_std_rows = np.full((n_chunk_valid, len(vel_grid)), np.nan, dtype=np.float64)
        for i, payload in enumerate(chunk_payloads):
            _, ccf_rows[i], ccf_std_rows[i] = compute_ccf_spline(
                w_usable,
                s_usable,
                e_usable,
                dq_usable,
                payload[4],
                payload[7],
                vel_grid=vel_grid,
                vel_bc=vel_bc,
                use_variance=True,
                line_set_velocity=v_seed,
                line_lefts=payload[5],
                line_rights=payload[6],
                spline=order_spline,
            )
    else:
        # The Lanczos order of the Numba CCF, 1 for linear interpolation
        interp_order = 1 if interp == "linear" else 3
        n_pix_max = max(len(t[0]) for t in chunk_payloads)
        n_line_max = max(len(t[4]) for t in chunk_payloads)
        wave_2d = np.full((n_chunk_valid, n_pix_max), np.nan, dtype=np.float64)
        s_use_2d = np.zeros((n_chunk_valid, n_pix_max), dtype=np.float64)
        sn_2d = np.zeros((n_chunk_valid, n_pix_max), dtype=np.float64)
        e_use_2d = np.zeros((n_chunk_valid, n_pix_max), dtype=np.float64)
        n_pix_arr = np.zeros(n_chunk_valid, dtype=np.int64)
        line_lambda_rest_2d = np.full((n_chunk_valid, n_line_max), np.nan, dtype=np.float64)
        line_left_rest_2d = np.full((n_chunk_valid, n_line_max), np.nan, dtype=np.float64)
        line_right_rest_2d = np.full((n_chunk_valid, n_line_max), np.nan, dtype=np.float64)
        line_w_2d = np.zeros((n_chunk_valid, n_line_max), dtype=np.float64)
        n_line_arr = np.zeros(n_chunk_valid, dtype=np.int64)
        for i, payload in enumerate(chunk_payloads):
            w_i, s_i, sn_i, e_i, ll_i, lo_i, hi_i, lw_i, _, _, _, _ = payload
            npix = len(w_i)
            nln = len(ll_i)
            wave_2d[i, :npix] = w_i
            s_use_2d[i, :npix] = s_i
            sn_2d[i, :npix] = sn_i
            e_use_2d[i, :npix] = e_i
            n_pix_arr[i] = npix
            line_lambda_rest_2d[i, :nln] = ll_i
            line_left_rest_2d[i, :nln] = lo_i
            line_right_rest_2d[i, :nln] = hi_i
            line_w_2d[i, :nln] = lw_i
            n_line_arr[i] = nln

        with numba_thread_scope(max_cores):
            ccf_rows, ccf_std_rows, _ = _calc_mask_ccf_chunks_numba(
                wave_2d,
                s_use_2d,
                e_use_2d,
                sn_2d,
                n_pix_arr,
                vel_grid,
                float(vel_bc),
                line_lambda_rest_2d,
                line_left_rest_2d,
                line_right_rest_2d,
                line_w_2d,
                n_line_arr,
                True,
                interp_order,
                int(TOPHAT_MASK_CCF_SEGMENT_SAMPLES),
            )
        # σ_CCF for the centroid: flux-propagated interpolator SE (σ_meas), not
        # line-to-line depth scatter.
        if ccf_std_rows.size > 0:
            sf = np.asarray(ccf_std_rows, dtype=np.float64)
            ccf_std_rows = np.where(np.isfinite(sf), np.maximum(0.0, sf), np.nan)

    rv_rows = np.full(n_chunk_valid, np.nan, dtype=np.float64)
    rv_err_rows = np.full(n_chunk_valid, np.nan, dtype=np.float64)

    # The mask CCF dips at the star's RV; negate it so the fit sees a peak
    y_fit = -ccf_rows

    # One Gaussian fit per chunk started at the seed, with the RV error from the photon
    # statistics of the CCF and the Queloz BIS. The pixel width is the median over the chunk's pixels.
    bis_rows = np.full(n_chunk_valid, np.nan, dtype=np.float64)
    bis_err_rows = np.full(n_chunk_valid, np.nan, dtype=np.float64)
    for i in range(n_chunk_valid):
        pix_size = median_pixel_dv_m_s(chunk_payloads[i][0])
        metrics = calc_ccf_metrics(
            vg_cc, y_fit[i], v_seed, ccf_std_rows[i], pix_size=pix_size, absorption=False, calc_bis=True,
        )
        rv_rows[i] = metrics.rv
        rv_err_rows[i] = metrics.rv_err
        if metrics.bis is not None:
            bis_rows[i] = metrics.bis
        if metrics.bis_err is not None:
            bis_err_rows[i] = metrics.bis_err

    all_bis: list[float] = []
    all_bis_errs: list[float] = []
    for i in range(n_chunk_valid):
        rv = float(rv_rows[i])
        rv_err = float(rv_err_rows[i])
        if not np.isfinite(rv):
            continue
        all_rvs.append(float(rv))
        all_rv_errs.append(rv_err)
        all_centers.append(float(centers[i]))
        all_wl_lo.append(float(wl_lo_arr[i]))
        all_wl_hi.append(float(wl_hi_arr[i]))
        all_n_good_out.append(int(n_good_arr[i]))
        all_bis.append(float(bis_rows[i]))
        all_bis_errs.append(float(bis_err_rows[i]))
        if return_ccf:
            all_ccf_rows.append(y_fit[i])
            all_ccf_preview_rows.append(y_fit[i])
            all_ccf_std_rows.append(ccf_std_rows[i].copy())
    if not all_rvs:
        return _empty(vel_grid)

    rvs_arr = np.asarray(all_rvs, dtype=np.float64)
    rv_errs_arr = np.asarray(all_rv_errs, dtype=np.float64)
    centers_arr = np.asarray(all_centers, dtype=np.float64)
    wl_lo_out = np.asarray(all_wl_lo, dtype=np.float64)
    wl_hi_out = np.asarray(all_wl_hi, dtype=np.float64)
    n_good_out = np.asarray(all_n_good_out, dtype=np.int32)
    bis_arr = np.asarray(all_bis, dtype=np.float64)
    bis_err_arr = np.asarray(all_bis_errs, dtype=np.float64)
    if return_ccf:
        ccf_2d = np.vstack(all_ccf_rows).astype(np.float64) if all_ccf_rows else np.empty((0, len(vel_grid)))
        ccf_preview_2d = (
            np.vstack(all_ccf_preview_rows).astype(np.float64)
            if all_ccf_preview_rows
            else np.empty((0, len(vel_grid)))
        )
        ccf_std_2d = (
            np.vstack(all_ccf_std_rows).astype(np.float64) if all_ccf_std_rows else np.empty((0, len(vel_grid)))
        )
    else:
        ccf_2d = None
        ccf_preview_2d = None
        ccf_std_2d = None
    return (
        rvs_arr,
        rv_errs_arr,
        centers_arr,
        vel_grid,
        ccf_2d,
        wl_lo_out,
        wl_hi_out,
        n_good_out,
        ccf_std_2d,
        ccf_preview_2d,
        bis_arr,
        bis_err_arr,
    )


# =============================================================================
# Line-mask per-fiber driver
# =============================================================================




def run_ccf_line_mask_for_fiber(
    spectrum: dict[int, dict[str, np.ndarray]],
    lines_by_order: dict[int, LineMask],
    vel_grid: np.ndarray,
    vel_bc: float,
    chunk_width_vel: float | str,
    line_width: float,
    interp: str,
    min_good_pixels: int,
    max_cores: int | None = None,
) -> Table:
    """
    Runs the line-mask CCF on every chunk of every order of one fiber and returns the per-chunk RVs and CCFs as an ``RVCCF_FIB*`` table.

    Each order is cut into chunks by ``chunk_width_vel``. The CCF of each chunk is computed on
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
    chunk_width_vel : float or str
        How each order is cut into chunks: ``"lbl"`` gives one chunk per line, ``"order"`` one
        chunk per order, and a number is the largest chunk width in km/s.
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

    # Line-by-line chunks are placed at the center velocity
    lbl_center = vel_center if chunk_width_vel == "lbl" else None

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
            chunk_width_vel=chunk_width_vel,
            vel_grid=vel_grid,
            vel_bc=vel_bc,
            max_cores=max_cores,
            return_ccf=True,
            min_good_pixels=min_good_pixels,
            interp=interp,
            line_mask_line_chunk_v_center_m_s=lbl_center,
            gaussian_seed_mean_m_s=vel_center,
            line_width_m_s=line_width,
        )
        order_rvs, order_errs, centers, _, ccf_2d, wl_lo, wl_hi, order_n_good, _, _, order_bis, order_bis_err = out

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

