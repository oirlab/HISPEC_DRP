"""Cross-correlation (CCF) and radial-velocity utilities.

The canonical overview of the CCF algorithms and conventions lives in the documentation:
``docs/source/algorithms/ccf.rst``.
"""
from __future__ import annotations

import logging
import math
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
from typing import Any, Literal

from astropy.table import Table
from astropy.modeling import fitting
from astropy.modeling.models import Const1D, Gaussian1D, Polynomial1D

try:
    from astropy.utils.exceptions import AstropyUserWarning
except ImportError:  # pragma: no cover
    AstropyUserWarning = UserWarning
from scipy.ndimage import median_filter
from astropy.stats import mad_std
from pathlib import Path

from hispecdrp.utils.physical_constants import C_M_S
from ..lanczos import MAX_LANCZOS_ORDER, get_lanczos_weights, interpolate_lanczos
from .line_masks import ORDER_EDGE_PIXELS, LineMask, restrict_mask_to_chunk
from ....datamodels.extensions import RVCCF_CCF_ELEM_DTYPE
from ....utils.parallelization_utils import (
    njit,
    numba_thread_scope,
    prange,
    resolve_numba_threads,
)
from ..spectral_utils import doppler_shift_wave
from ..cubic_spline import cubic_spline_build
from .ccf_spline import compute_ccf_spline
from .ccf_bisector import (
    CCFBisectorConfig,
    _ccf_rv_err_numeric_floor,
    _refine_ccf_rv_bisector_after_gaussian_fit,
)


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

# Line-mask CCF (``line_mask``): stored RVCCF / preview CCF rows are negated relative to the
# raw weighted mask statistic so
# the line appears as a maximum near the true RV. Pass ``ccf_line_mask_stored_negated=True``
# to :func:`fit_ccf_rv` when fitting those arrays; see ``diag["ccf_line_mask_stored_negated"]``.
LINE_MASK_CCF_STORED_NEGATED_FROM_RAW = True

# Weight buffer length for :func:`~hispecdrp.primitives.utils.lanczos.get_lanczos_weights`.
_MAX_PIXEL_INTERP_STENCIL = 2 * MAX_LANCZOS_ORDER

from .ccf_gauss_fit_numba import fit_ccf_rv_rows_numba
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

    Used for mask-line CCF chunking (:func:`rv_per_chunks_line_mask`), template
    :func:`rv_per_chunks`, and Numba order layouts so chunk counts follow a single rule.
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


def line_mask_line_window_velocity_half_width_m_s(
    wave: np.ndarray,
    order_tasks: list[tuple[int, int]],
    mask_lines: LineMask,
    v_center_m_s: float,
    vel_bc: float,
    min_good_pixels: int,
    half_width_m_s: float,
    v_step_m_s: float,
) -> tuple[float, float]:
    """
    Effective half-width (m/s) for a **uniform** centered CCF grid in line-window mode.

    **Obsolete.** Nothing in the DRP calls it; :func:`run_ccf_line_mask_for_fiber` now computes
    the half-width itself, because :func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_lines`
    needs it before the lines of each order are known.

    Returns the caller half-width (floored by a few velocity steps) for
    :func:`_make_velocity_grid`, plus the maximum Voronoi chunk
    Doppler span :math:`c\\,\\Delta\\lambda/\\lambda` for logging.

    The CCF grid is **not** expanded to the Voronoi chunk span: that produced
    :math:`10^5`--:math:`10^6`-point grids for sparse/line-by-line masks. Per-chunk
    mask membership still uses
    :func:`line_mask_chunk_restrict_velocity_range_m_s` with the chunk Δλ.
    """
    v_c = float(v_center_m_s)
    dv_max = 0.0
    for oi, _order in order_tasks:
        w_row = np.asarray(wave[oi], dtype=np.float64).ravel()
        wlo, whi, _ctr = build_line_mask_chunk_wavelength_intervals_line_by_line(
            w_row,
            mask_lines,
            v_center_m_s=v_c,
            vel_bc=vel_bc,
            min_good_pixels=int(min_good_pixels),
        )
        for k in range(int(len(wlo))):
            lam_m = 0.5 * (float(wlo[k]) + float(whi[k]))
            d_lam = float(whi[k]) - float(wlo[k])
            if lam_m > 0.0 and d_lam > 0.0 and math.isfinite(lam_m) and math.isfinite(d_lam):
                dv = C_M_S * d_lam / lam_m
                if math.isfinite(dv):
                    dv_max = max(dv_max, float(dv))
    half_w = float(half_width_m_s)
    pad = max(half_w, 5.0 * abs(float(v_step_m_s)))
    if not math.isfinite(pad) or pad <= 0.0:
        pad = half_w if math.isfinite(half_w) and half_w > 0.0 else abs(float(v_step_m_s)) * 5.0
    return float(pad), float(dv_max)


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


def count_mask_lines_in_observed_wavelength_interval(
    mask_lines: LineMask,
    wl_lo_um: float,
    wl_hi_um: float,
    v_center_m_s: float,
    vel_bc: float,
) -> int:
    """
    Count mask line segments with positive weight whose observed λ lies in ``[wl_lo_um, wl_hi_um]``.

    **Obsolete.** Nothing in the DRP calls it.

    A line is observed at ``center * (1 + v_center_m_s / c) / (1 + vel_bc / c)``.
    """
    lam_r = mask_lines.centers
    wt = mask_lines.weights
    if lam_r.size == 0:
        return 0
    lam_obs = doppler_shift_wave(lam_r, v_center_m_s, vel_bc)
    ok = np.isfinite(lam_obs) & np.isfinite(wt) & (wt > 0.0)
    lam_obs = lam_obs[ok]
    return int(np.sum((lam_obs >= float(wl_lo_um)) & (lam_obs <= float(wl_hi_um))))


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


# =============================================================================
# Broad / centered uniform velocity grids and CCF error-propagation helpers
# =============================================================================










def _nanmean_axis0_ignore_empty_columns(arr: np.ndarray) -> np.ndarray:
    """
    Column-wise mean of finite values (axis 0). Columns with no finite entries are NaN.

    Stacked CCF arrays often have velocity bins where **every** chunk row is NaN;
    ``np.nanmean(..., axis=0)`` then emits ``RuntimeWarning: Mean of empty slice``
    once per such column. This implementation matches ``nanmean`` for mixed
    finite/NaN columns but avoids that warning.
    """
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("_nanmean_axis0_ignore_empty_columns: expected a 2-D array")
    n_row, n_col = a.shape
    if n_col == 0:
        return np.array([], dtype=np.float64)
    if n_row == 0:
        return np.full(n_col, np.nan, dtype=np.float64)
    fin = np.isfinite(a)
    cnt = np.sum(fin, axis=0, dtype=np.float64)
    s = np.nansum(a, axis=0)
    out = np.full(n_col, np.nan, dtype=np.float64)
    ok = cnt > 0
    out[ok] = s[ok] / cnt[ok]
    return out


def _nan_stderr_of_mean_axis0(stacked_sigma: np.ndarray, stacked_ccf: np.ndarray) -> np.ndarray:
    """
    Standard error of ``nanmean(stacked_ccf, axis=0)`` when each row is an independent
    estimate with 1σ ``stacked_sigma[i, :]`` at each velocity.

    Uses :math:`\\sigma_{\\mu,j}=\\sqrt{\\sum_i \\sigma_{ij}^2}\\,/\\,n_j` where the sum
    and :math:`n_j` use the same rows as the column-wise mean (finite ``stacked_ccf``;
    only rows with finite nonnegative ``stacked_sigma`` contribute to the sum of
    variances). This matches the scale of the **mean** CCF; using
    ``sqrt(mean(σ²))`` instead would track a **typical single-row** σ and overstate
    uncertainty on the mean by ~ :math:`\\sqrt{n}` when rows are similar.
    """
    sig = np.asarray(stacked_sigma, dtype=np.float64)
    ccf = np.asarray(stacked_ccf, dtype=np.float64)
    if sig.shape != ccf.shape:
        raise ValueError("_nan_stderr_of_mean_axis0: sigma and ccf stacks must have the same shape")
    if ccf.ndim != 2:
        raise ValueError("_nan_stderr_of_mean_axis0: expected 2-D arrays")
    n_row, n_col = ccf.shape
    if n_col == 0:
        return np.array([], dtype=np.float64)
    if n_row == 0:
        return np.full(n_col, np.nan, dtype=np.float64)
    fin_ccf = np.isfinite(ccf)
    cnt = np.sum(fin_ccf, axis=0, dtype=np.float64)
    use = fin_ccf & np.isfinite(sig) & (sig >= 0)
    sum_sq = np.sum(np.where(use, sig**2, 0.0), axis=0)
    out = np.full(n_col, np.nan, dtype=np.float64)
    ok = cnt > 0
    out[ok] = np.sqrt(np.maximum(sum_sq[ok], 0.0)) / cnt[ok]
    return out


def _rv_err_slope_propagation_m_s(
    v_m_s: np.ndarray,
    y_ccf: np.ndarray,
    sigma_ccf: np.ndarray | None,
) -> float:
    """
    Diagonal error propagation σ_RV ≈ σ_y / ``|d(CCF)/dv|`` (m/s), v in m/s.

    Uses a robust high-percentile of ``|dCCF/dv|`` in the central part of the window so a
    single noisy bin does not dominate. When ``sigma_ccf`` is missing, uses ``mad_std``
    of ``y_ccf`` as a noise scale. The result is **not** clipped to an arbitrary
    upper bound; very large values indicate a near-flat CCF or tiny ``|dCCF/dv|``.
    """
    v0 = np.asarray(v_m_s, np.float64).ravel()
    y0 = np.asarray(y_ccf, np.float64).ravel()
    if v0.size != y0.size or v0.size < 5:
        return float("nan")
    s0 = None
    if sigma_ccf is not None:
        s0 = np.asarray(sigma_ccf, np.float64).ravel()
        if s0.size != v0.size:
            s0 = None

    m = np.isfinite(v0) & np.isfinite(y0)
    if s0 is not None:
        m &= np.isfinite(s0) & (s0 > 0)
    v, y = v0[m], y0[m]
    se = s0[m] if s0 is not None else None
    if v.size < 5:
        m2 = np.isfinite(v0) & np.isfinite(y0)
        v, y = v0[m2], y0[m2]
        se = s0[m2] if s0 is not None else None
    if v.size < 5:
        return float("nan")

    o = np.argsort(v)
    v = v[o]
    y = y[o]
    if se is not None:
        se = se[o]
    if float(np.nanmax(v)) <= float(np.nanmin(v)):
        return float("nan")
    dye = np.gradient(y, v)
    abs_g = np.abs(dye)
    lo, hi = np.nanquantile(v, [0.15, 0.85])
    cen = (v >= lo) & (v <= hi)
    if not np.any(cen):
        cen = np.ones_like(v, dtype=bool)
    g_use = abs_g[cen]
    g95 = float(np.nanpercentile(g_use, 95)) if g_use.size else float("nan")
    if not math.isfinite(g95) or g95 <= 0:
        g95 = float(np.nanmax(abs_g))
    if not math.isfinite(g95) or g95 <= 0:
        return float("nan")
    if se is not None and np.any(np.isfinite(se) & (se > 0)):
        sig_y = float(np.nanmedian(se[np.isfinite(se) & (se > 0)]))
    else:
        sig_y = float(mad_std(y, ignore_nan=True))
    if not math.isfinite(sig_y) or sig_y <= 0:
        return float("nan")
    est = sig_y / g95
    if not math.isfinite(est) or est <= 0:
        return float("nan")
    return float(est)


# =============================================================================
# RVCCF tables and flattened chunk wavelength bounds (L2 RVCCF_FIB* columns)
# =============================================================================


def flat_chunk_wl_lo_hi(
    wave_2d: np.ndarray,
    order_indices: np.ndarray,
    n_chunks_per_order: np.ndarray,
    chunk_start: np.ndarray,
    total_chunks: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Wavelength bounds per flattened chunk index (matches Numba chunking in
    :func:`_process_all_orders_ccf_numba_vgrid`).

    **Obsolete.** Nothing in the DRP calls it.
    """
    wl_lo = np.full(total_chunks, np.nan, dtype=np.float64)
    wl_hi = np.full(total_chunks, np.nan, dtype=np.float64)
    for j in range(len(order_indices)):
        oi = int(order_indices[j])
        w = wave_2d[oi]
        w_min = float(np.nanmin(w))
        w_max = float(np.nanmax(w))
        n_chunks = int(n_chunks_per_order[j])
        if n_chunks < 1 or not np.isfinite(w_min) or not np.isfinite(w_max) or w_max <= w_min:
            continue
        start = int(chunk_start[j])
        for k in range(n_chunks):
            idx = start + k
            if idx >= total_chunks:
                break
            wl_lo[idx] = w_min + k * (w_max - w_min) / n_chunks
            wl_hi[idx] = w_min + (k + 1) * (w_max - w_min) / n_chunks
    return wl_lo, wl_hi


# =============================================================================
# Gaussian CCF fit (LM + σ heuristics; config in km/s, public API in m/s)
# =============================================================================


def _gaussian_ccf_model(v: np.ndarray, amplitude: float, v0: float, sigma: float, baseline: float) -> np.ndarray:
    return amplitude * np.exp(-0.5 * ((v - v0) / np.maximum(sigma, 1e-10)) ** 2) + baseline


def clip_gaussian_plot_velocity_range_m_s(
    lo_m_s: float,
    hi_m_s: float,
    vel_grid_min: float | None = None,
    vel_grid_max: float | None = None,
    v_samples_m_s: np.ndarray | None = None,
) -> tuple[float, float]:
    """
    Bound ``[lo_m_s, hi_m_s]`` for evaluating a Gaussian CCF model.

    The returned interval is the intersection of ``[lo_m_s, hi_m_s]`` with the span of
    the CCF velocity axis (``vel_grid_*`` or ``v_samples_m_s``). With neither given,
    ``[lo_m_s, hi_m_s]`` is returned unchanged.
    """
    if vel_grid_min is None or vel_grid_max is None:
        if v_samples_m_s is not None and np.size(v_samples_m_s) > 0:
            va = np.asarray(v_samples_m_s, dtype=np.float64).ravel()
            gmin = float(np.nanmin(va))
            gmax = float(np.nanmax(va))
        else:
            return float(lo_m_s), float(hi_m_s)
    else:
        gmin = float(vel_grid_min)
        gmax = float(vel_grid_max)
    lo = max(float(lo_m_s), gmin)
    hi = min(float(hi_m_s), gmax)
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
        lo, hi = gmin, gmax
    return lo, hi


@dataclass
class CCFFitConfig:
    """
    Tunables for :func:`fit_ccf_rv` two-pass Gaussian + constant fits to :math:`\\mathrm{CCF}(v)`.

    Velocity windows in the first and second pass are expressed in **km s\\ :sup:`−1`**
    (``*_km_s`` fields); RV results from :func:`fit_ccf_rv` are still returned in **m s\\ :sup:`−1`**.
    """

    # Wider windows help the LM Gaussian recover a sensible baseline away from the peak.
    pass1_half_width_km_s: float = 800.0
    pass2_half_width_km_s: float = 120.0
    initial_stddev_km_s: float = 5.0
    min_points: int = 5
    emission_strength_ratio: float = 1.02
    cal_mask_methods: frozenset = frozenset({"thar", "lfc", "etalon"})
    # Levenberg–Marquardt iterations per Gaussian fit (χ² with optional inverse-variance weights).
    levmar_maxiter: int = 1500
    # Unclipped prefit passes on the **full** velocity window (no point removal): repeated
    # LM fits to drive χ² down before any sigma-clipping refinement.
    sigma_clip_unclipped_prefit_passes: int = 2
    # After prefit, this many iterations: fit → clip outliers → refit (each pass uses LM).
    sigma_clip_enable: bool = True
    sigma_clip_max_iter: int = 10
    # MAD multiplier for residual clipping after prefit (tighter than relaxed).
    sigma_clip_n_sigma: float = 4.0
    # Weaker clipping for the first few post-prefit rounds (keep more points while refining).
    sigma_clip_n_sigma_relaxed: float = 6.0
    sigma_clip_relax_first_clip_iters: int = 3
    sigma_clip_min_keep_frac: float = 0.30
    # How to merge gradient-based CCF error with LevMar covariance when both pass plausibility.
    # ``"max"`` is more conservative than historic ``"min"`` (often gave tiny σ_RV).
    rv_err_cov_combine: str = "max"


# Lighter LevMar / σ-clip budget for :func:`finalize_ccf_preview_dict` only (Plotly metadata).
# Pipeline RV fits on order-mean CCFs keep the default :class:`CCFFitConfig`.
CCF_PREVIEW_SLOT_FIT_CONFIG = CCFFitConfig(
    levmar_maxiter=450,
    sigma_clip_unclipped_prefit_passes=1,
    sigma_clip_max_iter=6,
)


def delta_vel_per_pixel(wl_um: float) -> float:
    """
    Rough echelle resolving element per detector pixel in velocity units (m/s).

    Uses the HISPEC-style mapping ``order ≈ 147 / λ (µm)`` and ``n_pix = 4096`` so
    ``Δv ≈ c / (order · n_pix)``. This is a **diagnostic** scale for CCF sampling
    and error heuristics, not a physical FWHM.

    With :math:`\\Delta v = c\\,(\\Delta\\lambda/\\lambda)`, center wavelength
    :math:`\\lambda \\approx 147/\\,{\\rm order}` µm, and pixel width
    :math:`\\Delta\\lambda \\approx (147/{\\rm order}^2)/4096` µm, this gives
    :math:`\\Delta v = c / ({\\rm order}\\cdot4096)` m/s. Typical L2 scales:
    BSPEC (orders ~110–148) ~494–665 m/s per pixel; RSPEC (orders ~60–97)
    ~755–1220 m/s per pixel.

    Parameters
    ----------
    wl_um : float
        Wavelength in micron (positive, finite).

    Returns
    -------
    float
        Δv per pixel (m/s), or NaN if ``wl_um`` is non-finite or non-positive.
    """
    if not np.isfinite(wl_um) or wl_um <= 0:
        return float("nan")
    return float(C_M_S / (max(147.0 / wl_um, 1.0) * 4096.0))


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


def _levmar_lsq_fit(ft, init, *args, **kwargs):
    """
    Run :class:`~astropy.modeling.fitting.LevMarLSQFitter`.

    Ill-conditioned fits can make ``scipy.optimize.leastsq`` overflow when forming
    ``cov_x``; downstream code already rejects non-physical covariances via ``_lm``.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return ft(init, *args, **kwargs)


def _gaussian_preview_params_from_peak_up_ccf(
    vel_grid: np.ndarray,
    ccf_peak_up: np.ndarray,
    rv_m_s: float,
    rv_err_m_s: float,
    fit_ok: bool,
    config: CCFFitConfig | None = None,
    gaussian_seed_mean_m_s: float | None = None,
) -> tuple[dict, dict]:
    """
    Build ``params`` / ``diagnostics`` for mask-line preview overlays when RV comes from
    :func:`~hispecdrp.primitives.utils.ccf.ccf_gauss_fit_numba.fit_ccf_rv_rows_numba`.
    """
    cfg = config or CCFFitConfig()
    vg = np.asarray(vel_grid, dtype=np.float64).ravel()
    y = np.asarray(ccf_peak_up, dtype=np.float64).ravel()
    v0 = float(rv_m_s)
    sig = float(cfg.initial_stddev_km_s) * 1000.0
    amp = float("nan")
    base = float("nan")
    if fit_ok and np.isfinite(v0):
        half = max(2500.0, 2.5 * sig)
        loc = np.isfinite(vg) & np.isfinite(y) & (vg >= v0 - half) & (vg <= v0 + half)
        if int(np.count_nonzero(loc)) < 5:
            loc = np.isfinite(vg) & np.isfinite(y)
        if int(np.count_nonzero(loc)) >= 3:
            vl = vg[loc]
            yl = y[loc]
            peak = float(np.nanmax(yl))
            mn = float(np.nanmin(yl))
            if peak > mn:
                mid = mn + 0.5 * (peak - mn)
                above = vl[yl >= mid]
                if above.size >= 2:
                    fwhm = float(np.nanmax(above) - np.nanmin(above))
                    if fwhm > 0.0:
                        sig = max(sig, fwhm / 2.355)
            sig = max(float(sig), 1.0)
            g = np.exp(-0.5 * ((vl - v0) / sig) ** 2)
            mat = np.column_stack((g, np.ones(vl.size, dtype=np.float64)))
            coeff, _res, rank, _s = np.linalg.lstsq(mat, yl, rcond=None)
            if int(rank) >= 2 and np.all(np.isfinite(coeff)):
                amp = float(coeff[0])
                base = float(coeff[1])
            else:
                base = float(np.nanmedian(yl))
                amp = max(peak - base, 0.0)
    if not np.isfinite(amp):
        amp = 0.0
    if not np.isfinite(base):
        base = float(np.nanmedian(y[np.isfinite(y)])) if np.any(np.isfinite(y)) else 0.0
    params = {
        "amplitude": float(amp),
        "v0": v0,
        "sigma": float(sig),
        "baseline": float(base),
    }
    diag: dict = {
        "fit_ok": bool(fit_ok and np.isfinite(v0) and np.isfinite(rv_err_m_s)),
        "ccf_line_mask_forced_peak_up_profile": True,
        "ccf_line_mask_stored_negated": True,
        "fit_via_numba_line_mask": True,
        "lm_gaussian_width_plausible": bool(fit_ok and sig > 0.0),
        "used_covariance_for_error": False,
        "used_sigma_fallback": False,
        "used_gradient_ccf_error": False,
        "used_ccf_pointwise_error": False,
        "profile": "absorption",
        "ccf_dir_style": "up",
        "message": "mask-line stored CCF via fit_ccf_rv_rows_numba",
    }
    if gaussian_seed_mean_m_s is not None and math.isfinite(float(gaussian_seed_mean_m_s)):
        diag["gaussian_seed_mean_m_s"] = float(gaussian_seed_mean_m_s)
    return params, diag


def _fit_ccf_rv_line_mask_stored_negated_via_numba(
    vel_grid: np.ndarray,
    ccf: np.ndarray,
    v_step_m_s: float,
    n_good: int | None,
    return_params: bool,
    ccf_err: np.ndarray | None,
    config: CCFFitConfig | None,
    gaussian_seed_mean_m_s: float | None,
) -> tuple:
    """Mask-line stored CCF rows: use the same Numba centroid as the RVCCF pipeline."""
    cfg = config or CCFFitConfig()
    vg = np.asarray(vel_grid, dtype=np.float64).ravel()
    y0 = np.asarray(ccf, dtype=np.float64).ravel()
    ok_mask = np.isfinite(vg) & np.isfinite(y0)
    if int(np.sum(ok_mask)) < int(cfg.min_points):
        nan_pair = (np.nan, np.nan)
        if return_params:
            return nan_pair + ({}, {"fit_ok": False, "message": "insufficient valid points"})
        return nan_pair

    err_row: np.ndarray | None = None
    if ccf_err is not None:
        er0 = np.asarray(ccf_err, dtype=np.float64).ravel()
        if er0.size == vg.size and np.any(np.isfinite(er0) & (er0 > 0)):
            err_row = er0.reshape(1, -1)

    rv_arr, err_arr, ok_arr = fit_ccf_rv_rows_numba(
        vg,
        y0.reshape(1, -1),
        ccf_err_rows=err_row,
        gaussian_seed_mean_m_s=gaussian_seed_mean_m_s,
        pass1_half_width_m_s=float(cfg.pass1_half_width_km_s) * 1000.0,
        pass2_half_width_m_s=float(cfg.pass2_half_width_km_s) * 1000.0,
        initial_stddev_m_s=float(cfg.initial_stddev_km_s) * 1000.0,
        levmar_maxiter=int(cfg.levmar_maxiter),
        min_points=int(cfg.min_points),
        max_cores=1,
    )
    fit_ok = int(ok_arr[0]) == 1
    rv_ms = float(rv_arr[0]) if fit_ok else float("nan")
    rv_err_ms = float(err_arr[0]) if fit_ok else float("nan")
    if not return_params:
        return rv_ms, rv_err_ms
    params, diag = _gaussian_preview_params_from_peak_up_ccf(
        vg,
        y0,
        rv_ms,
        rv_err_ms,
        fit_ok=fit_ok,
        config=cfg,
        gaussian_seed_mean_m_s=gaussian_seed_mean_m_s,
    )
    return rv_ms, rv_err_ms, params, diag


def fit_ccf_rv(
    vel_grid: np.ndarray,
    ccf: np.ndarray,
    v_step_m_s: float,
    n_good: int | None = None,
    return_params: bool = False,
    ccf_err: np.ndarray | None = None,
    mask_method: str | None = None,
    config: CCFFitConfig | None = None,
    vel_span_m_s_per_pixel: float | None = None,
    two_pass: bool = True,
    ccf_line_mask_stored_negated: bool | None = None,
    gaussian_seed_mean_m_s: float | None = None,
):
    """
    Fit a Gaussian plus constant baseline to a precomputed CCF and return RV ± error in m s⁻¹.

    Uses a robust emission/absorption profile guess, :class:`~astropy.modeling.models.Gaussian1D`
    plus :class:`~astropy.modeling.models.Const1D` on the CCF in a sliding velocity
    window. The constant baseline is **fixed** to the median of the CCF samples in each fit
    window (not a free LM parameter).
    One or two Levenberg–Marquardt passes each use a **wide** velocity
    window (see :class:`CCFFitConfig`) to stabilize the Gaussian **amplitude** and width.
    Within each window the fitter runs **unclipped** χ² passes on the full sample
    (repeated LM with ``levmar_maxiter``), then **sigma-clipping** refinement with relaxed
    thresholds on the first clipping rounds. Formal uncertainty may use a KPF-inspired
    ``ccf_error`` scaling when plausible, else covariance from the fitter, else a
    σ/√n fallback.

    Parameters
    ----------
    vel_grid : np.ndarray
        Velocity samples (m s⁻¹), usually sorted (uniform broad or centered window).
    ccf : np.ndarray
        CCF values on the same grid.
    v_step_m_s : float
        Effective **finest** velocity spacing (m s⁻¹) for plausibility checks and
        ``n_sp`` scaling — the step of the uniform ``vel_grid``.
    n_good : int or None, optional
        Number of good spectral pixels in the chunk (for fallback error scaling).
    return_params : bool, optional
        If True, return ``(rv, rv_err, params_dict, diag_dict)``; else ``(rv, rv_err)``.
    mask_method : str or None, optional
        If in ``CCFFitConfig.cal_mask_methods``, use absorption-style calibration
        peak logic.
    config : CCFFitConfig or None, optional
        Override fit windows and thresholds.
    vel_span_m_s_per_pixel : float or None, optional
        Spectral sampling scale passed into error heuristics.
    two_pass : bool, optional
        If True (default), run a second fit narrowed around the first mean.
    ccf_err : np.ndarray or None, optional
        Per-sample CCF uncertainty (same shape as ``ccf``). When finite and
        predominantly positive, Levenberg–Marquardt fits use ``weights = 1/ccf_err²``
        on the raw CCF samples in each pass window.
    ccf_line_mask_stored_negated : bool or None, optional
        When not ``None``, recorded in the diagnostics dict (when ``return_params`` is
        True) as ``"ccf_line_mask_stored_negated"``. Use ``True`` for mask-line CCF rows
        produced by :func:`rv_per_chunks_line_mask` / :func:`run_ccf_line_mask_for_fiber`
        (stored convention: negated from the raw weighted mask statistic so the peak is
        near the true RV). When ``True``, the fitter **does not** use the data-driven
        emission/absorption heuristic: it assumes a **peak-up** line (positive
        :class:`~astropy.modeling.models.Gaussian1D` amplitude in scaled units, seed at the
        discrete maximum) and sets ``Gaussian1D.amplitude`` lower bound to ``0`` so LM
        cannot flip to a spurious negative-lobe solution on flat mask CCFs.
        ``None`` (default) omits the key — caller convention unknown.
    gaussian_seed_mean_m_s : float or None, optional
        When ``ccf_line_mask_stored_negated`` is true and this lies on the velocity grid, the
        discrete peak seed uses **argmax(CCF)** restricted to samples within a local
        window around this value (typically ``ccf_input_velocity``), instead of the global maximum
        on the full grid. That avoids spurious seeds on stacked mean CCFs and aligns pass-1 with
        the injected search center.

    Returns
    -------
    tuple
        If ``return_params`` is False: ``(rv_ms, rv_err_ms)``.
        If True: ``(rv_ms, rv_err_ms, params, diag)`` with fitted Gaussian parameters
        and diagnostic metadata.

    Notes
    -----
    Design parallels public KPF PRV CCF-fitting ideas; see module ``References``.
    When both the gradient-based CCF error and the Levenberg–Marquardt covariance on
    the Gaussian mean pass plausibility checks, :class:`CCFFitConfig` field
    ``rv_err_cov_combine`` chooses **``min``** (historic) or **``max``**
    (more conservative; default).

    **Self-consistency of ``ccf_err`` → ``rv_err`` (what is *not* done).**

    - ``ccf_err`` is used only as **diagonal** inverse-variance weights ``1/σ²`` on
      the **raw** CCF samples inside each fit window (Gaussian + constant model). For the line-mask primitive (``line_mask``),
      those σ come from the weighted SD of per-line :math:`F\\,\\mathrm{SN}` about the
      chunk CCF, then combined across chunks as a standard error of the mean; this is
      not a full propagation from pixel flux errors, and **bin-to-bin correlations** in
      :math:`v` are ignored.
    - The Levenberg–Marquardt **covariance** on the Gaussian mean (when returned by
      Astropy) is a **local** linearization error for the weighted nonlinear fit; it
      does not add systematic terms from model mismatch (true line profile ≠ Gaussian).
    - The **gradient-based** ``_gradient_ccf_err_km`` branch uses gradients of the **raw** CCF
      (``√|CCF|`` scaling) and **does not** use ``ccf_err``. It returns **0** if any
      CCF sample in the fit window is **negative**, so for strongly absorption-shaped
      curves the gradient branch may be inactive and ``rv_err`` relies on covariance or
      fallbacks. With ``rv_err_cov_combine="min"``, **``min(gradient, cov)``** can still
      yield an **optimistically small** ``rv_err``; default ``"max"`` is more conservative.
    - If the LM Gaussian **width** collapses toward zero, the formal covariance on the
      mean can reach ~1e-16 m/s while still passing ``_ok_err``; such fits set
      ``diag["lm_gaussian_width_plausible"]=False``, drop the covariance branch, and
      combine ``rv_err`` with :func:`_rv_err_slope_propagation_m_s` (CCF + ``ccf_err``)
      and a widened ``σ/√n`` fallback using ``v_step``.
    - When the LevMar **covariance** is used for ``rv_err``, slope propagation is still
      computed for ``diag["rv_err_slope_propagation_m_s"]`` but is **not** forced as a
      minimum on ``rv_err`` (no 200 km/s-style floor from ``max(rv_err, σ_slope)``).
    """
    cfg = config or CCFFitConfig()
    if bool(ccf_line_mask_stored_negated):
        return _fit_ccf_rv_line_mask_stored_negated_via_numba(
            vel_grid,
            ccf,
            v_step_m_s,
            n_good,
            return_params=return_params,
            ccf_err=ccf_err,
            config=cfg,
            gaussian_seed_mean_m_s=gaussian_seed_mean_m_s,
        )
    _ccf_line_mask_diag: dict[str, bool] = {}
    if ccf_line_mask_stored_negated is not None:
        _ccf_line_mask_diag["ccf_line_mask_stored_negated"] = bool(ccf_line_mask_stored_negated)

    def _fail(msg: str, **ctx):
        d = {
            "fit_ok": False,
            "used_covariance_for_error": False,
            "used_sigma_fallback": False,
            "used_gradient_ccf_error": False,
            "used_ccf_pointwise_error": False,
            "sigma_clip_enabled": bool(cfg.sigma_clip_enable),
            "sigma_clip_iterations": 0,
            "sigma_clip_n_points_initial": 0,
            "sigma_clip_n_points_final": 0,
            "rv_err_cov_combine": str(cfg.rv_err_cov_combine),
            "applied_slope_propagation_floor": False,
            "message": msg,
        }
        if ctx:
            d["debug_context"] = ctx
            logger.warning("CCF fit: %s | %s", msg, ctx)
        else:
            logger.warning("CCF fit: %s", msg)
        d.update(_ccf_line_mask_diag)
        return (np.nan, np.nan, {}, d) if return_params else (np.nan, np.nan)

    vg = np.asarray(vel_grid, np.float64).ravel()
    y0 = np.asarray(ccf, np.float64).ravel()
    ok = np.isfinite(vg) & np.isfinite(y0)
    n_ok_pre = int(np.sum(ok))
    if n_ok_pre < cfg.min_points + 2:
        return _fail(
            "insufficient valid points",
            fit_stage="input_grid",
            reason="Too few finite (velocity, CCF) pairs after masking non-finite values",
            n_finite_pairs=n_ok_pre,
            min_pairs_required=int(cfg.min_points + 2),
            min_points_fit_config=int(cfg.min_points),
            raw_grid_size=int(vg.size),
        )
    vm, y = vg[ok], y0[ok]
    y_err_ok: np.ndarray | None = None
    if ccf_err is not None:
        er0 = np.asarray(ccf_err, np.float64).ravel()
        if er0.size == vg.size:
            y_err_ok = er0[ok]
    v_step_fit = float(v_step_m_s)
    vk = vm / 1000.0
    mm = str(mask_method).lower() if mask_method else ""
    forced_line_mask_peak_up = False
    if mm in cfg.cal_mask_methods:
        profile, seed_ms = "absorption", float(vm[int(np.nanargmax(y))])
    elif bool(ccf_line_mask_stored_negated):
        # Mask-line CCF rows use :data:`LINE_MASK_CCF_STORED_NEGATED_FROM_RAW`: the physical line
        # sits at a **maximum** on the stored grid. The generic emission/absorption heuristic
        # mislabels nearly-flat weighted mask CCFs and flips the Gaussian sign, so LM chases the
        # wrong extremum. Fix profile to the code path that uses a **positive** Gaussian
        # amplitude and seeds at the discrete maximum (same convention as cal-mask absorption).
        profile = "absorption"
        forced_line_mask_peak_up = True
        v_lo, v_hi = float(np.min(vm)), float(np.max(vm))
        v_span = float(v_hi - v_lo) if vm.size > 1 else 0.0
        g_seed = gaussian_seed_mean_m_s
        if (
            g_seed is not None
            and math.isfinite(float(g_seed))
            and v_lo <= float(g_seed) <= v_hi
            and v_span > 0.0
        ):
            g0 = float(g_seed)
            # Wide enough around the injected / scout RV, narrow enough to reject a higher
            # spurious extremum on the opposite end of a short window.
            half_w = max(3500.0, 0.38 * v_span)
            msk = (vm >= g0 - half_w) & (vm <= g0 + half_w)
            if int(np.count_nonzero(msk)) >= int(cfg.min_points):
                yy, vv = y[msk], vm[msk]
                seed_ms = float(vv[int(np.nanargmax(yy))])
            else:
                seed_ms = float(vm[int(np.nanargmax(y))])
        else:
            seed_ms = float(vm[int(np.nanargmax(y))])
    else:
        med = float(np.median(y))
        imx, imn = int(np.nanargmax(y)), int(np.nanargmin(y))
        profile = (
            "emission"
            if (med - y[imn]) > cfg.emission_strength_ratio * max(y[imx] - med, 1e-30)
            else "absorption"
        )
        seed_ms = float(vm[imn if profile == "emission" else imx])
    rv_gk = seed_ms / 1000.0
    # Use caller's effective step (recomputing mean spacing here biased gradient errors high).
    vstep_k = float(v_step_fit) / 1000.0
    vsp_k = (
        float(vel_span_m_s_per_pixel) / 1000.0
        if vel_span_m_s_per_pixel and np.isfinite(vel_span_m_s_per_pixel) and vel_span_m_s_per_pixel > 0
        else vstep_k
    )

    vk_span_km = float(np.nanmax(vk) - np.nanmin(vk)) if vk.size > 1 else 0.0
    # Short / line-window grids: cap LM pass half-widths to a fraction of the actual
    # velocity span.  Otherwise default pass widths (~hundreds of km) flatten the CCF in the
    # fit window when ``ccf_line_mask_stored_negated`` uses a fixed baseline.
    narrow_v_for_hw_cap = (
        vk_span_km > 0.0
        and math.isfinite(vk_span_km)
        and bool(ccf_line_mask_stored_negated)
    )
    if narrow_v_for_hw_cap:
        eps_km = max(1e-6, 2.0 * vstep_k)
        hw_cap1 = max(eps_km, 0.48 * vk_span_km)
        hw_cap2 = max(eps_km, 0.42 * vk_span_km)
        hw1_km = min(float(cfg.pass1_half_width_km_s), float(hw_cap1))
        hw2_km = min(float(cfg.pass2_half_width_km_s), float(hw_cap2))
    else:
        hw1_km = float(cfg.pass1_half_width_km_s)
        hw2_km = float(cfg.pass2_half_width_km_s)

    def _lm(mo, ft):
        if hasattr(mo, "mean_0"):
            mk, sk = float(mo.mean_0.value), abs(float(mo.stddev_0.value))
            mean_pname = "mean_0"
        else:
            mk, sk = float(mo.mean.value), abs(float(mo.stddev.value))
            mean_pname = "mean"
        sm = None
        fi = getattr(ft, "fit_info", {}) or {}
        pc = fi.get("param_cov")
        if pc is None:
            pc = fi.get("cov_x")
        if pc is not None:
            try:
                pc = np.asarray(pc, np.float64)
                j = list(mo.param_names).index(mean_pname)
                if pc.shape[0] > j and pc[j, j] > 0:
                    sm = float(math.sqrt(pc[j, j]))
            except Exception:
                pass
        return mk, sk, sm

    def _pass(center_km: float, hw_km: float, sd0: float, ft):
        lo, hi = center_km - hw_km, center_km + hw_km
        sel = (vk >= lo) & (vk <= hi)
        if not np.any(sel):
            return None, np.array([]), float("nan"), float("nan"), 0.0, False, {}, np.array([]), np.array([])
        gx0 = vk[sel]
        gy00 = y[sel]
        fin = np.isfinite(gx0) & np.isfinite(gy00)
        gx0, gy00 = gx0[fin], gy00[fin]
        if gy00.size < cfg.min_points:
            return None, gx0, float("nan"), float("nan"), 0.0, False, {}, np.array([]), np.array([])
        wts0 = None
        used_pw = False
        if y_err_ok is not None:
            ge = np.asarray(y_err_ok[sel], np.float64)[fin]
            good_w = np.isfinite(ge) & (ge > 0)
            if int(np.count_nonzero(good_w)) >= cfg.min_points:
                med_e = float(np.nanmedian(ge[good_w]))
                floor = max(med_e * 1e-6, 1e-30)
                ge_safe = np.where(good_w, ge, floor)
                wts0 = 1.0 / (ge_safe * ge_safe)
                used_pw = True

        n_start = int(gx0.size)
        min_keep = max(cfg.min_points, int(math.ceil(cfg.sigma_clip_min_keep_frac * n_start)))
        clip_info: dict = {
            "sigma_clip": bool(cfg.sigma_clip_enable),
            "iterations": 0,
            "n_start": n_start,
            "n_final": n_start,
            "prefit_unclipped_passes": int(cfg.sigma_clip_unclipped_prefit_passes),
        }

        def _one_fit(gx: np.ndarray, gy0: np.ndarray, wts: np.ndarray | None):
            gy = np.asarray(gy0, dtype=np.float64)
            b0 = float(np.nanmedian(gy))
            gy_det = gy - b0
            span = abs(float(np.nanmax(gy_det) - np.nanmin(gy_det))) * 100.0
            amp = (
                max(-1e7, float(np.nanmin(gy_det)) - span)
                if profile == "emission"
                else min(1e7, float(np.nanmax(gy_det)) + span)
            )
            if bool(ccf_line_mask_stored_negated):
                amp = max(float(amp), 1e-30)
            init = Gaussian1D(amplitude=amp, mean=center_km, stddev=sd0) + Const1D(amplitude=b0)
            if bool(ccf_line_mask_stored_negated):
                init.amplitude_0.min = 0.0
            init.amplitude_1.fixed = True
            gx_lo = float(np.min(gx))
            gx_hi = float(np.max(gx))
            if gx_hi > gx_lo and hasattr(init, "mean_0"):
                init.mean_0.min = gx_lo
                init.mean_0.max = gx_hi
            mi = int(max(50, min(int(cfg.levmar_maxiter), 50_000)))
            if wts is not None:
                return _levmar_lsq_fit(ft, init, gx, gy, weights=wts, maxiter=mi)
            return _levmar_lsq_fit(ft, init, gx, gy, maxiter=mi)

        gx_w = gx0
        gy0_w = gy00
        wts_w = wts0
        best_g = None
        best_bmed = 0.0
        best_gx = gx_w
        snap_gy0 = np.array([], dtype=np.float64)
        snap_ge = np.array([], dtype=np.float64)

        try:
            prefit = max(0, int(cfg.sigma_clip_unclipped_prefit_passes))
            if cfg.sigma_clip_enable:
                clip_max = max(0, int(cfg.sigma_clip_max_iter))
                total_it = prefit + clip_max
            else:
                clip_max = 0
                total_it = max(1, prefit) if prefit > 0 else 1

            for it in range(total_it):
                if gx_w.size < cfg.min_points:
                    break
                g = _one_fit(gx_w, gy0_w, wts_w)
                pred = np.asarray(g(gx_w), dtype=np.float64)
                resid = gy0_w - pred
                best_g = g
                best_bmed = (
                    float(g.amplitude_1.value)
                    if hasattr(g, "amplitude_1")
                    else float(np.nanmedian(gy0_w))
                )
                best_gx = gx_w
                snap_gy0 = np.asarray(gy0_w, dtype=np.float64).copy()
                if wts_w is not None:
                    snap_ge = (1.0 / np.sqrt(np.maximum(wts_w, 1e-300))).astype(np.float64)
                else:
                    snap_ge = np.full(snap_gy0.shape, np.nan, dtype=np.float64)
                clip_info["iterations"] = it + 1
                if not cfg.sigma_clip_enable:
                    continue
                if it >= total_it - 1:
                    break
                # Unclipped χ² passes: refit on full window only (no point removal).
                if it < prefit:
                    continue
                # Sigma-clipping refinement (relaxed threshold for first few clip rounds).
                clip_idx = it - prefit
                sigma_mult = (
                    float(cfg.sigma_clip_n_sigma_relaxed)
                    if clip_idx < int(cfg.sigma_clip_relax_first_clip_iters)
                    else float(cfg.sigma_clip_n_sigma)
                )
                med_r = float(np.median(resid))
                mad = float(np.median(np.abs(resid - med_r)))
                sig_rob = 1.4826 * mad
                span_y = float(np.nanmax(resid) - np.nanmin(resid)) if resid.size else 1.0
                sig_rob = max(sig_rob, 1e-9 * max(abs(span_y), 1.0))
                thr = float(sigma_mult) * sig_rob
                keep = np.abs(resid) <= thr
                n_kept = int(np.count_nonzero(keep))
                if n_kept >= gx_w.size:
                    break
                if n_kept < min_keep:
                    break
                gx_w = gx_w[keep]
                gy0_w = gy0_w[keep]
                if wts_w is not None:
                    wts_w = wts_w[keep]
            clip_info["n_final"] = int(best_gx.size) if best_g is not None else 0
            if best_g is None:
                return (
                    None,
                    gx0,
                    lo * 1000.0,
                    hi * 1000.0,
                    0.0,
                    used_pw,
                    clip_info,
                    np.array([]),
                    np.array([]),
                )
            return (
                best_g,
                best_gx,
                lo * 1000.0,
                hi * 1000.0,
                best_bmed,
                used_pw,
                clip_info,
                snap_gy0,
                snap_ge,
            )
        except Exception:
            return (
                None,
                gx0,
                lo * 1000.0,
                hi * 1000.0,
                0.0,
                used_pw,
                clip_info,
                np.array([]),
                np.array([]),
            )

    def _gradient_ccf_err_km(fw_km: float, rv0_km: float) -> float:
        v = np.asarray(vk, np.float64).ravel()
        c = np.asarray(y, np.float64).ravel()
        m = np.isfinite(v) & np.isfinite(c)
        v, c = v[m], c[m]
        if v.size < 3 or fw_km <= 0:
            return 0.0
        dv = np.diff(np.sort(v))
        pos = dv[(dv > 0) & np.isfinite(dv)]
        vs = float(np.min(pos)) if pos.size > 0 else 0.0
        if vs <= 0:
            return 0.0
        nsp = 1.0 if not (np.isfinite(vsp_k) and vsp_k > 0) else vs / vsp_k
        s2 = (v >= rv0_km - fw_km * 0.5) & (v <= rv0_km + fw_km * 0.5)
        vf, cf = v[s2], c[s2]
        if cf.size == 0 or np.any(cf < 0):
            return 0.0
        ns = np.sqrt(np.maximum(cf, 1e-30))
        g = np.gradient(cf, vf)
        top = float(np.sqrt(np.sum((g / ns) ** 2)))
        bot = float(np.sqrt(np.sum(cf)))
        if top <= 0 or bot <= 0:
            return 0.0
        return 1.0 / ((top / bot) * (nsp**0.5) * bot)

    def _ok_err(e: float, sig: float, vstep: float) -> bool:
        """
        Accept finite, positive formal errors.

        Reject only non-finite values, non-positive values, or numerical blow-ups.
        When the fitted Gaussian width ``sig`` (m/s) is known and positive, reject
        covariances vastly larger than ``max(100·σ, 25·vstep)`` (unphysical vs. the
        fitted line width). There is **no** upper cap at ~200 km/s tied to velocity
        grid spacing (that spacing used to reject ``e > 5000·vstep`` and masked valid
        large uncertainties).
        """
        if not (math.isfinite(e) and e > 0):
            return False
        if e > 1.0e15:
            return False
        if sig > 0 and e > max(100.0 * sig, 25.0 * max(vstep, 1e-9)):
            return False
        return True

    ft1 = fitting.LevMarLSQFitter()
    g1, gx1, vlo1, vhi1, med1, pw1, clip1, gy01, ge1 = _pass(
        rv_gk, hw1_km, cfg.initial_stddev_km_s, ft1
    )
    if g1 is None or gx1.size < cfg.min_points:
        fp_ctx: dict = {
            "fit_stage": "pass1",
            "reason": "LevMar did not return a usable model, or post-window sample count "
            "fell below min_points",
            "g1_is_none": g1 is None,
            "pass1_fit_sample_count": int(gx1.size),
            "min_points": int(cfg.min_points),
            "seed_mean_km_s": float(rv_gk),
            "pass1_half_width_km_s": float(hw1_km),
            "fit_window_m_s_lo": float(vlo1) if np.isfinite(vlo1) else None,
            "fit_window_m_s_hi": float(vhi1) if np.isfinite(vhi1) else None,
            "ccf_profile": profile,
            "velocity_grid_m_s_min": float(vm.min()),
            "velocity_grid_m_s_max": float(vm.max()),
            "n_velocity_points": int(vm.size),
            "v_step_effective_m_s": float(v_step_fit),
        }
        if isinstance(clip1, dict) and clip1:
            fp_ctx["sigma_clip_iterations"] = int(clip1.get("iterations", 0))
            fp_ctx["sigma_clip_n_start"] = int(clip1.get("n_start", 0))
            fp_ctx["sigma_clip_n_final"] = int(clip1.get("n_final", 0))
        return _fail("first-pass fit failed", **fp_ctx)
    m1k, _, _ = _lm(g1, ft1)
    if not (float(gx1.min()) <= m1k <= float(gx1.max())):
        gx_min, gx_max = float(gx1.min()), float(gx1.max())
        ow_ctx = {
            "fit_stage": "pass1_post_lm",
            "reason": "LevMar Gaussian mean (km/s) lies outside the velocity abscissa of "
            "samples retained in the pass-1 window (after any sigma-clipping)",
            "fitted_mean_km_s": float(m1k),
            "fit_samples_v_km_min": gx_min,
            "fit_samples_v_km_max": gx_max,
            "fit_window_m_s_lo": float(vlo1),
            "fit_window_m_s_hi": float(vhi1),
            "pass1_half_width_km_s": float(hw1_km),
            "n_points_in_pass1_window": int(gx1.size),
            "seed_mean_km_s": float(rv_gk),
            "ccf_profile": profile,
            "velocity_grid_m_s_min": float(vm.min()),
            "velocity_grid_m_s_max": float(vm.max()),
            "n_velocity_points": int(vm.size),
            "v_step_effective_m_s": float(v_step_fit),
            "ccf_y_min": float(np.nanmin(y)),
            "ccf_y_max": float(np.nanmax(y)),
        }
        if not math.isfinite(m1k):
            ow_ctx["mean_side"] = "non_finite_mean"
        elif m1k < gx_min:
            ow_ctx["mean_offset_km_s"] = float(gx_min - m1k)
            ow_ctx["mean_side"] = "below_sample_min"
        elif m1k > gx_max:
            ow_ctx["mean_offset_km_s"] = float(m1k - gx_max)
            ow_ctx["mean_side"] = "above_sample_max"
        if isinstance(clip1, dict):
            ow_ctx["sigma_clip_iterations"] = int(clip1.get("iterations", 0))
            ow_ctx["sigma_clip_n_start"] = int(clip1.get("n_start", 0))
            ow_ctx["sigma_clip_n_final"] = int(clip1.get("n_final", 0))
        return _fail("mean outside window", **ow_ctx)
    best_g, best_ft, best_gx, best_vlo, best_vhi = g1, ft1, gx1, vlo1, vhi1
    used_pw_fit = pw1
    clip_used = clip1
    snap_y0, snap_ge = gy01, ge1
    pw = 1
    if two_pass:
        ft2 = fitting.LevMarLSQFitter()
        g2, gx2, vlo2, vhi2, med2, pw2, clip2, gy02, ge02 = _pass(
            m1k,
            hw2_km,
            float(np.clip(cfg.initial_stddev_km_s, 0.05, 200.0)),
            ft2,
        )
        if g2 is not None and gx2.size >= cfg.min_points:
            m2k, _, _ = _lm(g2, ft2)
            r2 = m2k * 1000.0
            if vlo2 <= r2 <= vhi2 and float(gx2.min()) <= m2k <= float(gx2.max()):
                best_g, best_ft, best_gx, best_vlo, best_vhi = g2, ft2, gx2, vlo2, vhi2
                used_pw_fit = pw2
                clip_used = clip2
                snap_y0, snap_ge = gy02, ge02
                pw = 2

    mk, sk, sigc = _lm(best_g, best_ft)
    rv_ms, sig_ms = float(mk * 1000.0), float(sk * 1000.0)
    vstep = float(v_step_fit)
    # LM can drive Gaussian σ → ~0; formal covariance on the mean then hits ~1e-16 m/s while
    # _ok_err still accepts it (bound uses max(100·σ, 25·vstep)). Treat that as non-physical.
    lm_width_plausible = math.isfinite(sig_ms) and sig_ms >= max(1e-15, 1e-12 * vstep)
    sig_for_fb_ms = (
        float(sig_ms)
        if lm_width_plausible
        else max(vstep, 1e-12) if math.isfinite(vstep) and vstep > 0 else max(float(sig_ms), 1e-12)
    )
    fw_km = 2.0 * (hw2_km if pw == 2 else hw1_km)
    ek = _gradient_ccf_err_km(fw_km, mk)
    ek_ms = float(ek * 1000.0)
    ek_ok = ek > 0 and np.isfinite(ek_ms) and _ok_err(ek_ms, sig_ms, vstep)
    cov_ms = (
        float(sigc * 1000.0)
        if (sigc is not None and np.isfinite(sigc) and float(sigc) > 0)
        else float("nan")
    )
    cov_ok = math.isfinite(cov_ms) and cov_ms > 0 and _ok_err(cov_ms, sig_ms, vstep)
    if not lm_width_plausible:
        cov_ok = False

    n_fit = max(int(best_gx.size), 1)
    rv_err_fb = float(sig_for_fb_ms / math.sqrt(float(n_fit)))
    if n_good is not None and int(n_good) > 0:
        rv_err_fb = max(rv_err_fb, float(sig_for_fb_ms / math.sqrt(float(n_good))))

    comb = str(cfg.rv_err_cov_combine).lower().strip()
    if comb not in ("min", "max"):
        comb = "max"

    used_gradient = used_cov = used_fb = False
    if cov_ok and ek_ok:
        rv_err_ms = min(cov_ms, ek_ms) if comb == "min" else max(cov_ms, ek_ms)
        used_gradient = True
        used_cov = True
        msg = f"{'min' if comb == 'min' else 'max'}(gradient ccf_error, LevMar cov)"
    elif cov_ok:
        rv_err_ms = cov_ms
        used_cov = True
        msg = "LevMar cov"
    elif ek_ok:
        rv_err_ms = ek_ms
        used_gradient = True
        msg = "gradient ccf_error"
    else:
        rv_err_ms = rv_err_fb
        used_fb = True
        if ek > 0 and np.isfinite(ek):
            msg = "σ/√n (gradient ccf_error implausible)"
        elif sigc is not None and np.isfinite(float(sigc)) and float(sigc) > 0:
            msg = "σ/√n (LevMar cov implausible)"
        else:
            msg = "σ/√n fallback"

    slope_prop_ms = float("nan")
    applied_slope_floor = False
    if snap_y0.size >= 5 and best_gx.size == snap_y0.size:
        se_slope = snap_ge if np.any(np.isfinite(snap_ge) & (snap_ge > 0)) else None
        slope_prop_ms = _rv_err_slope_propagation_m_s(best_gx * 1000.0, snap_y0, se_slope)
    if math.isfinite(slope_prop_ms) and slope_prop_ms > 0 and not used_cov:
        rv_err_ms = max(rv_err_ms, slope_prop_ms)
        applied_slope_floor = True

    rv_err_ms = max(rv_err_ms, _ccf_rv_err_numeric_floor(vstep))

    _amp = float(best_g.amplitude_0.value)
    _baseline = float(best_g.amplitude_1.value)
    amplitude_from_peak_fallback = False
    if (
        bool(ccf_line_mask_stored_negated)
        and _amp <= 0.0
        and snap_y0.size > 0
        and hasattr(best_g, "amplitude_0")
    ):
        peak = float(np.nanmax(snap_y0))
        base = float(_baseline) if np.isfinite(float(_baseline)) else peak
        ph = peak - base
        if math.isfinite(ph) and ph > 0.0:
            _amp = ph
            amplitude_from_peak_fallback = True
    params = {
        "amplitude": _amp,
        "v0": rv_ms,
        "sigma": sig_ms,
        "baseline": _baseline,
    }
    diag = {
        "fit_ok": True,
        "ccf_line_mask_forced_peak_up_profile": bool(forced_line_mask_peak_up),
        "used_covariance_for_error": used_cov,
        "used_sigma_fallback": used_fb,
        "used_gradient_ccf_error": used_gradient,
        "used_ccf_pointwise_error": bool(used_pw_fit),
        "message": msg,
        "ccf_velocity_grid_min_m_s": float(np.min(vm)),
        "ccf_velocity_grid_max_m_s": float(np.max(vm)),
        "fit_v_lo": float(best_vlo),
        "fit_v_hi": float(best_vhi),
        "profile": profile,
        "fit_pass_used": pw,
        "ccf_dir_style": "up" if profile == "absorption" else "down",
        "sigma_clip_enabled": bool(clip_used.get("sigma_clip", cfg.sigma_clip_enable)),
        "sigma_clip_iterations": int(clip_used.get("iterations", 0)),
        "sigma_clip_n_points_initial": int(clip_used.get("n_start", 0)),
        "sigma_clip_n_points_final": int(clip_used.get("n_final", best_gx.size)),
        "rv_err_cov_combine": comb,
        "lm_gaussian_width_plausible": bool(lm_width_plausible),
        "rv_err_slope_propagation_m_s": slope_prop_ms,
        "applied_slope_propagation_floor": bool(applied_slope_floor),
        "ccf_amplitude_from_peak_fallback": bool(amplitude_from_peak_fallback),
    }
    diag.update(_ccf_line_mask_diag)
    if gaussian_seed_mean_m_s is not None and math.isfinite(float(gaussian_seed_mean_m_s)):
        diag["gaussian_seed_mean_m_s"] = float(gaussian_seed_mean_m_s)
    return (rv_ms, rv_err_ms, params, diag) if return_params else (rv_ms, rv_err_ms)


# =============================================================================
# Numba per-chunk log-λ CCF + Python Gaussian RV (many orders at once)
# =============================================================================



def _ccf_rv_from_ccf(
    vel_grid: np.ndarray,
    ccf: np.ndarray,
    v_step: float,
    n_good: int,
    vel_span_m_s_per_pixel: float | None = None,
    min_good_pixels: int = 10,
    ccf_bisector_config: CCFBisectorConfig | None = None,
) -> tuple[float, float]:
    """Gaussian fit to CCF for final RV; else grid peak / HWHM.

    ``ccf_bisector_config`` is retained for API compatibility. Bisector refine is not
    used for the reported RV.
    """
    ccf = np.asarray(ccf, dtype=np.float64)
    n_vel = len(ccf)
    if n_good < int(min_good_pixels) or n_vel < 3 or not np.any(np.isfinite(ccf)):
        return np.nan, np.nan
    ccf_max = float(np.nanmax(ccf))
    ccf_min = float(np.nanmin(ccf))
    i_max = int(np.nanargmax(ccf))
    rv = float(vel_grid[i_max])
    if not np.isfinite(ccf_max):
        return np.nan, np.nan
    if ccf_max <= ccf_min or not np.isfinite(ccf_min):
        return rv, float(max(v_step * 2.0, _ccf_rv_err_numeric_floor(v_step)))

    vsp = (
        float(vel_span_m_s_per_pixel)
        if vel_span_m_s_per_pixel is not None and np.isfinite(vel_span_m_s_per_pixel) and vel_span_m_s_per_pixel > 0
        else None
    )
    rv_fit, err_fit, params, _diag = fit_ccf_rv(
        vel_grid,
        ccf,
        v_step,
        n_good=n_good,
        vel_span_m_s_per_pixel=vsp,
        return_params=True,
    )
    if np.isfinite(rv_fit) and np.isfinite(err_fit) and err_fit > 0.0:
        return float(rv_fit), float(err_fit)

    half = (ccf_max + ccf_min) / 2.0
    below = np.where(ccf[:i_max] <= half)[0]
    above = np.where(ccf[i_max:] <= half)[0]
    left = int(below[-1]) if len(below) else 0
    right = i_max + int(above[0]) if len(above) else n_vel - 1
    hwhm = (right - left) * v_step * 0.5
    ng = max(int(n_good), 1)
    return rv, float(max(hwhm / math.sqrt(float(ng)), _ccf_rv_err_numeric_floor(v_step)))


@njit(cache=True)
def _ccf_chunk_ccf_numba(
    ln_lam: np.ndarray,
    spec: np.ndarray,
    spec_err: np.ndarray,
    good: np.ndarray,
    template_ln: np.ndarray,
    template_flux: np.ndarray,
    v_min: float,
    v_max: float,
    v_step: float,
    ccf_out: np.ndarray,
    min_good_pixels: int,
    vel_bc: float,
) -> int:
    """
    Weighted cross-correlation CCF(v) for one chunk. Writes ``ccf_out`` (length
    n_vel); returns count of good spectral pixels (for error scaling).
    """
    n_good = 0
    for i in range(len(good)):
        if good[i]:
            n_good += 1
    if n_good < min_good_pixels:
        return n_good

    n_pix = len(ln_lam)
    # Inverse-variance weights (same as 1/spec_err² with floor); reused for every v.
    inv_w = np.empty(n_pix)
    for i in range(n_pix):
        if good[i] and np.isfinite(spec_err[i]) and spec_err[i] > 0:
            inv_w[i] = 1.0 / max(spec_err[i] * spec_err[i], 1e-30)
        else:
            inv_w[i] = 0.0

    n_vel = len(ccf_out)
    for i in range(n_vel):
        ccf_out[i] = np.nan

    zb1 = 1.0 + vel_bc / C_M_S
    if zb1 <= 0.0:
        zb1 = 1.0

    # One CCF sample per trial velocity: shift template in lnλ, interpolate to data pixels.
    for iv in range(n_vel):
        v = v_min + iv * v_step
        delta_ln = math.log((1.0 + v / C_M_S) / zb1)
        t_ln_shifted = template_ln + delta_ln
        t_at_data = np.interp(ln_lam, t_ln_shifted, template_flux)
        # Weighted means of data and template at this v (same pixels as masked_ccf_rv).
        sum_w = 0.0
        sum_d = 0.0
        sum_t = 0.0
        n_use = 0
        for i in range(n_pix):
            if (
                good[i]
                and inv_w[i] > 0.0
                and np.isfinite(t_at_data[i])
                and t_at_data[i] != 0.0
            ):
                w = inv_w[i]
                sum_w += w
                sum_d += spec[i] * w
                sum_t += t_at_data[i] * w
                n_use += 1
        if n_use < 5:
            continue
        d_mean = sum_d / sum_w
        t_mean = sum_t / sum_w
        # Weighted covariance (mean-subtracted); same definition as Python masked_ccf_rv.
        cov = 0.0
        for i in range(n_pix):
            if (
                good[i]
                and inv_w[i] > 0.0
                and np.isfinite(t_at_data[i])
                and t_at_data[i] != 0.0
            ):
                w = inv_w[i]
                cov += (spec[i] - d_mean) * (t_at_data[i] - t_mean) * w
        ccf_out[iv] = cov / sum_w

    return n_good


@njit(cache=True)
def _ccf_chunk_ccf_numba_vgrid(
    ln_lam: np.ndarray,
    spec: np.ndarray,
    spec_err: np.ndarray,
    good: np.ndarray,
    template_ln: np.ndarray,
    template_flux: np.ndarray,
    vel_grid: np.ndarray,
    ccf_out: np.ndarray,
    min_good_pixels: int,
    vel_bc: float,
) -> int:
    """Same as :func:`_ccf_chunk_ccf_numba` but samples at arbitrary ``vel_grid`` (m/s)."""
    n_good = 0
    for i in range(len(good)):
        if good[i]:
            n_good += 1
    if n_good < min_good_pixels:
        return n_good

    n_pix = len(ln_lam)
    inv_w = np.empty(n_pix)
    for i in range(n_pix):
        if good[i] and np.isfinite(spec_err[i]) and spec_err[i] > 0:
            inv_w[i] = 1.0 / max(spec_err[i] * spec_err[i], 1e-30)
        else:
            inv_w[i] = 0.0

    n_vel = len(ccf_out)
    for i in range(n_vel):
        ccf_out[i] = np.nan

    zb1 = 1.0 + vel_bc / C_M_S
    if zb1 <= 0.0:
        zb1 = 1.0

    for iv in range(n_vel):
        v = float(vel_grid[iv])
        delta_ln = math.log((1.0 + v / C_M_S) / zb1)
        t_ln_shifted = template_ln + delta_ln
        t_at_data = np.interp(ln_lam, t_ln_shifted, template_flux)
        sum_w = 0.0
        sum_d = 0.0
        sum_t = 0.0
        n_use = 0
        for i in range(n_pix):
            if (
                good[i]
                and inv_w[i] > 0.0
                and np.isfinite(t_at_data[i])
                and t_at_data[i] != 0.0
            ):
                w = inv_w[i]
                sum_w += w
                sum_d += spec[i] * w
                sum_t += t_at_data[i] * w
                n_use += 1
        if n_use < 5:
            continue
        d_mean = sum_d / sum_w
        t_mean = sum_t / sum_w
        cov = 0.0
        for i in range(n_pix):
            if (
                good[i]
                and inv_w[i] > 0.0
                and np.isfinite(t_at_data[i])
                and t_at_data[i] != 0.0
            ):
                w = inv_w[i]
                cov += (spec[i] - d_mean) * (t_at_data[i] - t_mean) * w
        ccf_out[iv] = cov / sum_w

    return n_good


@njit(parallel=True, cache=True)
def _process_all_orders_ccf_numba_vgrid(
    wave_2d: np.ndarray,
    spec_2d: np.ndarray,
    spec_err_2d: np.ndarray,
    dq_2d: np.ndarray,
    do_not_use: int,
    template_ln: np.ndarray,
    template_flux: np.ndarray,
    order_indices: np.ndarray,
    n_chunks_per_order: np.ndarray,
    chunk_start: np.ndarray,
    vel_grid: np.ndarray,
    n_vel: int,
    all_ccf: np.ndarray,
    all_n_good: np.ndarray,
    all_wl: np.ndarray,
    min_good_pixels: int,
    vel_bc: float,
) -> None:
    """Computes the template CCF of every chunk of the listed orders on the velocity grid ``vel_grid`` (m/s).

    Each order is split into ``n_chunks_per_order`` chunks of equal wavelength width. The CCF of
    flattened chunk ``i`` is written to ``all_ccf[i]``, its number of good pixels to
    ``all_n_good[i]`` and its central wavelength to ``all_wl[i]``. Orders run in parallel.
    """
    n_processed = len(order_indices)

    for idx in prange(n_processed):
        oi = order_indices[idx]
        w = wave_2d[oi]
        s = spec_2d[oi]
        e = spec_err_2d[oi]
        d = dq_2d[oi]
        n_pix = len(w)
        mask = np.empty(n_pix, dtype=np.bool_)
        for i in range(n_pix):
            mask[i] = (d[i] & do_not_use) != 0
        good = np.empty(n_pix, dtype=np.bool_)
        for i in range(n_pix):
            good[i] = not mask[i] and np.isfinite(s[i]) and np.isfinite(e[i]) and e[i] > 0

        w_min = np.nanmin(w)
        w_max = np.nanmax(w)
        ln_min = np.log(w_min) - 0.01
        ln_max = np.log(w_max) + 0.01
        n_tpl = 0
        for i in range(len(template_ln)):
            if template_ln[i] >= ln_min and template_ln[i] <= ln_max:
                n_tpl += 1
        if n_tpl < 20:
            continue
        t_ln = np.empty(n_tpl)
        t_flux = np.empty(n_tpl)
        j = 0
        for i in range(len(template_ln)):
            if template_ln[i] >= ln_min and template_ln[i] <= ln_max:
                t_ln[j] = template_ln[i]
                t_flux[j] = template_flux[i]
                j += 1

        ccf_row = np.empty(n_vel)
        n_chunks = n_chunks_per_order[idx]
        start = chunk_start[idx]
        for k in range(n_chunks):
            lam_lo = w_min + k * (w_max - w_min) / n_chunks
            lam_hi = w_min + (k + 1) * (w_max - w_min) / n_chunks
            in_chunk = np.empty(n_pix, dtype=np.bool_)
            chunk_len = 0
            for i in range(n_pix):
                if k == n_chunks - 1:
                    in_chunk[i] = w[i] >= lam_lo and w[i] <= lam_hi
                else:
                    in_chunk[i] = w[i] >= lam_lo and w[i] < lam_hi
                if in_chunk[i]:
                    chunk_len += 1
            wl_c = 0.5 * (lam_lo + lam_hi)
            all_wl[start + k] = wl_c
            if chunk_len < 20:
                all_n_good[start + k] = 0
                continue
            ln_lam_c = np.empty(chunk_len)
            spec_c = np.empty(chunk_len)
            spec_err_c = np.empty(chunk_len)
            good_c = np.empty(chunk_len, dtype=np.bool_)
            j = 0
            for i in range(n_pix):
                if in_chunk[i]:
                    ln_lam_c[j] = np.log(w[i])
                    spec_c[j] = s[i]
                    spec_err_c[j] = e[i]
                    good_c[j] = good[i]
                    j += 1
            ng = _ccf_chunk_ccf_numba_vgrid(
                ln_lam_c,
                spec_c,
                spec_err_c,
                good_c,
                t_ln,
                t_flux,
                vel_grid,
                ccf_row,
                min_good_pixels,
                vel_bc,
            )
            all_n_good[start + k] = ng
            for iv in range(n_vel):
                all_ccf[start + k, iv] = ccf_row[iv]


def process_all_orders_rvs_numba(
    wave_2d: np.ndarray,
    spec_2d: np.ndarray,
    spec_err_2d: np.ndarray,
    dq_2d: np.ndarray,
    do_not_use: int,
    template_ln: np.ndarray,
    template_flux: np.ndarray,
    order_indices: np.ndarray,
    n_chunks_per_order: np.ndarray,
    chunk_start: np.ndarray,
    vel_grid: np.ndarray,
    return_ccf: bool = False,
    numba_threads: int | None = None,
    min_good_pixels: int = 10,
    vel_bc: float = 0.0,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
):
    """
    Computes the template CCF of every chunk of every order on the velocity grid ``vel_grid`` and fits each chunk's RV.

    Numba fills the CCFs of all chunks, parallel over orders, and a Gaussian is then fitted to
    each chunk's CCF in Python. ``vel_grid`` is uniform, from :func:`_make_velocity_grid`, in m/s.
    This is the workhorse behind :func:`process_orders_rvs_numba_parallel`.
    """
    vel_grid = np.asarray(vel_grid, dtype=np.float64).ravel()
    n_vel = int(vel_grid.shape[0])
    if n_vel < 2:
        raise ValueError("vel_grid must contain at least two velocity samples (m/s)")
    v_step_fit = float(vel_grid[1] - vel_grid[0])

    n_processed = len(order_indices)
    total_chunks = int(chunk_start[n_processed - 1] + n_chunks_per_order[n_processed - 1])
    all_ccf = np.full((total_chunks, n_vel), np.nan, dtype=np.float64)
    all_n_good = np.zeros(total_chunks, dtype=np.int32)
    all_wl = np.empty(total_chunks, dtype=np.float64)
    all_wl[:] = np.nan
    all_rvs = np.empty(total_chunks, dtype=np.float64)
    all_rvs[:] = np.nan
    all_rv_errs = np.empty(total_chunks, dtype=np.float64)
    all_rv_errs[:] = np.nan

    nt = numba_threads if numba_threads is not None else 1
    logger.info(
        "CCF (Numba): starting CCF matrix fill (explicit vel_grid) total_chunks=%d n_vel=%d "
        "numba_threads=%d",
        total_chunks,
        n_vel,
        nt,
    )
    _process_all_orders_ccf_numba_vgrid(
        wave_2d,
        spec_2d,
        spec_err_2d,
        dq_2d,
        do_not_use,
        template_ln,
        template_flux,
        order_indices,
        n_chunks_per_order,
        chunk_start,
        vel_grid,
        n_vel,
        all_ccf,
        all_n_good,
        all_wl,
        int(min_good_pixels),
        float(vel_bc),
    )
    logger.info(
        "CCF (Numba): CCF matrix fill complete total_chunks=%d n_vel=%d",
        total_chunks,
        n_vel,
    )

    logger.info(
        "CCF (Python): starting per-chunk Gaussian RV fits total_chunks=%d",
        total_chunks,
    )
    n_fit_rows = 0
    mg = int(min_good_pixels)
    for i in range(total_chunks):
        if all_n_good[i] < mg:
            continue
        n_fit_rows += 1
        wl_c = float(all_wl[i])
        vspan = delta_vel_per_pixel(wl_c)
        if not np.isfinite(vspan):
            vspan = None
        rv, rv_err = _ccf_rv_from_ccf(
            vel_grid,
            all_ccf[i],
            v_step_fit,
            int(all_n_good[i]),
            vel_span_m_s_per_pixel=vspan,
            min_good_pixels=mg,
        )
        all_rvs[i] = rv
        all_rv_errs[i] = rv_err
    logger.info(
        "CCF (Python): per-chunk Gaussian fits complete rows_fitted=%d of total_chunks=%d",
        n_fit_rows,
        total_chunks,
    )

    if return_ccf:
        return all_rvs, all_rv_errs, all_wl, all_ccf, vel_grid, all_n_good
    return all_rvs, all_rv_errs, all_wl


def flat_chunk_echelle_orders(
    order_tasks: list,
    chunk_start: np.ndarray,
    n_flat: int,
) -> np.ndarray:
    """
    Echelle order number for each flattened chunk index (same packing as
    :func:`process_orders_rvs_numba_parallel`).

    ``chunk_start[j]`` is the global flat index of the first chunk of
    ``order_tasks[j]`` (``(order_row_index, echelle_order_number)``).

    Parameters
    ----------
    order_tasks : list of tuple
        ``(order_row_index, echelle_order_number)`` in the same order as used to build
        ``chunk_start`` and ``n_chunks_per_order``.
    chunk_start : np.ndarray
        Cumulative start index of each order’s chunks in the flattened ``all_rvs`` layout.
    n_flat : int
        Total number of chunk slots (rows) in the flattened arrays.

    Returns
    -------
    np.ndarray
        ``dtype`` int64, length ``n_flat``. For each flat chunk index ``i``, the
        echelle order number of the order that owns that chunk, or ``-1`` where
        ``i`` is out of range.
    """
    if n_flat <= 0 or not order_tasks:
        return np.array([], dtype=np.int64)
    chunk_start = np.asarray(chunk_start, dtype=np.int64)
    order_nums = np.array([int(t[1]) for t in order_tasks], dtype=np.int64)
    ii = np.arange(n_flat, dtype=np.int64)
    j = np.searchsorted(chunk_start, ii, side="right") - 1
    valid = (j >= 0) & (j < len(order_tasks))
    out = np.full(n_flat, -1, dtype=np.int64)
    out[valid] = order_nums[j[valid]]
    return out


def process_orders_rvs_numba_parallel(
    wave_2d: np.ndarray,
    spec_2d: np.ndarray,
    spec_err_2d: np.ndarray,
    dq_2d: np.ndarray,
    do_not_use: int,
    template_ln: np.ndarray,
    template_flux: np.ndarray,
    chunk_width_vel: float | str,
    order_tasks: list,
    vel_grid: np.ndarray,
    max_cores: int | None = None,
    return_ccf: bool = False,
    min_good_pixels: int = 10,
    vel_bc: float = 0.0,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    | tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]
):
    """
    Stellar-RV fast path: many orders × wavelength chunks in one call.

    Flattens ``order_tasks`` into chunk index arrays, runs
    :func:`process_all_orders_rvs_numba` (Numba CCF + Python Gaussian fit per chunk),
    and optionally sets Numba thread count via ``max_cores``.

    Parameters
    ----------
    wave_2d : np.ndarray, shape (n_orders, n_pix)
        Wavelength in micron.
    spec_2d, spec_err_2d : np.ndarray
        Flux and uncertainty per order.
    dq_2d : np.ndarray, uint32
        Data quality flags.
    do_not_use : int
        Bit mask; pixels with ``(dq & do_not_use) != 0`` are excluded.
    template_ln, template_flux : np.ndarray
        Full stellar template.
    chunk_width_vel : float or str
        The largest chunk width along an order in km/s, or ``"order"`` for one chunk per
        order (see :func:`get_order_chunk_count`).
    order_tasks : list of tuple
        ``(order_row_index, order_number)`` for each order to include.
    max_cores : int, optional
        Numba parallel thread count for the order-parallel CCF loop. ``None`` or
        ``0`` uses all logical CPUs (see :func:`~hispecdrp.utils.parallelization_utils.resolve_numba_threads`).
        ``1`` forces single-threaded execution (reproducible, slower).
    return_ccf : bool, optional
        If ``True``, also return per-chunk CCF stacks, the velocity grid, per-chunk
        ``order_indices``, and per-chunk good-pixel counts for previews / RVCCF
        supplements (see implementation return tuple).
    vel_grid : np.ndarray
        The uniform velocity grid of the CCF in m/s, from :func:`_make_velocity_grid`.
    min_good_pixels : int, optional
        Minimum good spectral pixels per chunk for CCF evaluation and Gaussian
        RV fit (same role as ``ccf_min_good_pixels`` on :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`).
    vel_bc : float, optional
        Barycentric velocity (m/s) in :math:`\\ln\\lambda` template shifts,
        :math:`\\Delta\\ln\\lambda = \\ln\\frac{1+v/c}{1+v_{\\rm bc}/c}`.

    Returns
    -------
    all_rvs : np.ndarray
        Per-chunk RV (m/s), 1-D flattened over all orders.
    all_rv_errs : np.ndarray
        Per-chunk uncertainty (m/s).
    all_wl : np.ndarray
        Chunk center wavelength (micron).
    n_chunks_per_order, chunk_start : np.ndarray
        Chunk layout (always returned). Use with :func:`flat_chunk_echelle_orders`
        to map flat chunk index → echelle order number.
    all_ccf, vel_grid, order_indices, all_n_good : np.ndarray, optional
        Extra arrays when ``return_ccf`` is True (for preview / RVCCF supplement columns).

    Notes
    -----
    **Performance:** Phase A (Numba ``prange`` over orders) fills
    ``total_chunks × n_vel`` with ``n_vel = len(vel_grid)``. Phase B
    runs :func:`fit_ccf_rv` per chunk in a serial Python loop. Dominant levers:
    ``numba_threads`` (``max_cores``) for Phase A, and a coarser ``vel_grid`` if acceptable
    for the use case.
    """
    if not order_tasks:
        empty = (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )
        z64 = np.array([], dtype=np.int64)
        if return_ccf:
            return empty + (
                np.zeros((0, 0), dtype=np.float64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.int32),
                z64,
                z64,
                z64,
            )
        return empty + (z64, z64)
    wave_2d = np.asarray(wave_2d, dtype=np.float64)
    spec_2d = np.asarray(spec_2d, dtype=np.float64)
    spec_err_2d = np.asarray(spec_err_2d, dtype=np.float64)
    dq_2d = np.asarray(dq_2d, dtype=np.uint32)
    template_ln = np.asarray(template_ln, dtype=np.float64)
    template_flux = np.asarray(template_flux, dtype=np.float64)

    order_indices = np.array([oi for oi, _ in order_tasks], dtype=np.int64)
    n_chunks_per_order = np.array([
        get_order_chunk_count(
            float(np.nanmin(wave_2d[oi])),
            float(np.nanmax(wave_2d[oi])),
            chunk_width_vel,
        )
        for oi, _ in order_tasks
    ], dtype=np.int64)
    chunk_start = np.zeros(len(order_indices), dtype=np.int64)
    for i in range(1, len(order_indices)):
        chunk_start[i] = chunk_start[i - 1] + n_chunks_per_order[i - 1]

    nthr = resolve_numba_threads(max_cores)
    total_chunks_layout = int(chunk_start[-1] + n_chunks_per_order[-1])
    logger.info(
        "CCF: process_orders_rvs_numba_parallel n_order_tasks=%d total_chunks=%d "
        "chunk_width_vel=%s return_ccf=%s numba_threads=%d vel_grid=[%.2f, %.2f] n_vel=%d",
        len(order_tasks),
        total_chunks_layout,
        chunk_width_vel,
        return_ccf,
        nthr,
        float(vel_grid[0]),
        float(vel_grid[-1]),
        len(vel_grid),
    )
    # Flattened (order, chunk) RV list; parallelized over orders inside Numba.
    with numba_thread_scope(max_cores):
        if return_ccf:
            all_rvs, all_rv_errs, all_wl, all_ccf, vel_grid, all_n_good = process_all_orders_rvs_numba(
                wave_2d,
                spec_2d,
                spec_err_2d,
                dq_2d,
                do_not_use,
                template_ln,
                template_flux,
                order_indices,
                n_chunks_per_order,
                chunk_start,
                vel_grid,
                return_ccf=True,
                numba_threads=nthr,
                min_good_pixels=int(min_good_pixels),
                vel_bc=vel_bc,
            )
            return (
                all_rvs,
                all_rv_errs,
                all_wl,
                all_ccf,
                vel_grid,
                all_n_good,
                n_chunks_per_order,
                chunk_start,
                order_indices,
            )
        all_rvs, all_rv_errs, all_wl = process_all_orders_rvs_numba(
            wave_2d,
            spec_2d,
            spec_err_2d,
            dq_2d,
            do_not_use,
            template_ln,
            template_flux,
            order_indices,
            n_chunks_per_order,
            chunk_start,
            vel_grid,
            return_ccf=False,
            numba_threads=nthr,
            min_good_pixels=int(min_good_pixels),
            vel_bc=vel_bc,
        )
        return all_rvs, all_rv_errs, all_wl, n_chunks_per_order, chunk_start


# =============================================================================
# Parallel CCF preview slot fits and Plotly / RVCCF preview payload assembly
# =============================================================================


def _ccf_preview_finalize_n_workers(n_slots: int) -> int:
    """
    Worker count for parallel Gaussian + refine in :func:`finalize_ccf_preview_dict`.

    Set ``HISPECDRP_CCF_PREVIEW_SLOT_THREADS`` to a positive int to cap workers; ``1`` forces
    sequential (legacy behavior). Unset or invalid: ``min(n_slots, cpu_count)``.
    """
    raw = os.environ.get("HISPECDRP_CCF_PREVIEW_SLOT_THREADS", "").strip()
    if raw:
        try:
            n = int(raw)
        except ValueError:
            n = 0
        if n < 1:
            return max(1, min(n_slots, os.cpu_count() or 4))
        return max(1, min(n, n_slots))
    return max(1, min(n_slots, os.cpu_count() or 4))


def _fit_ccf_preview_slot_worker(
    sl: dict,
    vs: float,
    ccf_line_mask_stored_negated: bool | None = None,
    line_mask_gaussian_seed_mean_m_s: float | None = None,
    ccf_bisector_config: CCFBisectorConfig | None = None,
) -> tuple[dict, dict | None]:
    """
    One slot: :func:`fit_ccf_rv` with :data:`CCF_PREVIEW_SLOT_FIT_CONFIG`, then bisector
    RV for pipeline/preview metadata (:func:`_refine_ccf_rv_bisector_after_gaussian_fit`).
    Thread-safe (no shared mutable state).

    """
    wl = sl.get("wl_lo", np.nan)
    if not np.isfinite(wl):
        wl = sl.get("wl_hi", np.nan)
    vsp = delta_vel_per_pixel(float(wl))
    ce = sl.get("ccf_err")
    ccf_err_arg = np.asarray(ce, np.float64) if ce is not None else None
    y_slot = np.asarray(sl["ccf"], np.float64)
    v_slot = np.asarray(sl["v"], np.float64)
    rv, rv_err, params, diag = fit_ccf_rv(
        v_slot,
        y_slot,
        vs,
        return_params=True,
        vel_span_m_s_per_pixel=vsp if np.isfinite(vsp) else None,
        ccf_err=ccf_err_arg,
        config=CCF_PREVIEW_SLOT_FIT_CONFIG,
        ccf_line_mask_stored_negated=ccf_line_mask_stored_negated,
        gaussian_seed_mean_m_s=line_mask_gaussian_seed_mean_m_s,
    )
    gaussian_fit = {
        "rv": rv,
        "rv_err": rv_err,
        "params": params,
        "diagnostics": diag,
    }
    bisector_fit: dict | None = None
    if bool(diag.get("fit_ok")) and np.isfinite(rv):
        rv_bi, err_bi, bmeta = _refine_ccf_rv_bisector_after_gaussian_fit(
            v_slot,
            y_slot,
            vs,
            ccf_err=ccf_err_arg,
            config=ccf_bisector_config,
            gaussian_seed_mean_m_s=float(rv),
        )
        if rv_bi is not None and math.isfinite(float(rv_bi)):
            bisector_fit = {
                "rv": float(rv_bi),
                "rv_err": (
                    float(err_bi)
                    if err_bi is not None and math.isfinite(float(err_bi)) and float(err_bi) > 0
                    else float("nan")
                ),
                "diagnostics": bmeta if isinstance(bmeta, dict) else {},
            }
    return gaussian_fit, bisector_fit


def _fit_ccf_preview_slots_line_mask_numba(
    slots: list[dict],
    v_step: float,
    line_mask_gaussian_seed_mean_m_s: float | None = None,
    config: CCFFitConfig | None = None,
) -> list[tuple[dict, dict | None]]:
    """
    Batch Gaussian fits for mask-line preview slots (same Numba path as RVCCF).

    Avoids calling :func:`fit_ccf_rv_rows_numba` from multiple threads inside
    :func:`finalize_ccf_preview_dict` (Numba workqueue is not thread-safe).
    """
    if not slots:
        return []
    cfg = config or CCF_PREVIEW_SLOT_FIT_CONFIG
    v_slot = np.asarray(slots[0]["v"], dtype=np.float64).ravel()
    rows = np.vstack([np.asarray(sl["ccf"], dtype=np.float64).ravel() for sl in slots])
    if rows.shape[1] != v_slot.size:
        raise ValueError("preview slots must share the same velocity grid")

    err_rows: np.ndarray | None = None
    err_list: list[np.ndarray] = []
    for sl in slots:
        ce = sl.get("ccf_err")
        if ce is None:
            err_list = []
            break
        err_list.append(np.asarray(ce, dtype=np.float64).ravel())
    if err_list and len(err_list) == len(slots):
        err_rows = np.vstack(err_list)

    rv_arr, err_arr, ok_arr = fit_ccf_rv_rows_numba(
        v_slot,
        rows,
        ccf_err_rows=err_rows,
        gaussian_seed_mean_m_s=line_mask_gaussian_seed_mean_m_s,
        pass1_half_width_m_s=float(cfg.pass1_half_width_km_s) * 1000.0,
        pass2_half_width_m_s=float(cfg.pass2_half_width_km_s) * 1000.0,
        initial_stddev_m_s=float(cfg.initial_stddev_km_s) * 1000.0,
        levmar_maxiter=int(cfg.levmar_maxiter),
        min_points=int(cfg.min_points),
        max_cores=None,
    )

    results: list[tuple[dict, dict | None]] = []
    for i, sl in enumerate(slots):
        fit_ok = int(ok_arr[i]) == 1
        rv_ms = float(rv_arr[i]) if fit_ok else float("nan")
        rv_err_ms = float(err_arr[i]) if fit_ok else float("nan")
        y_slot = rows[i]
        params, diag = _gaussian_preview_params_from_peak_up_ccf(
            v_slot,
            y_slot,
            rv_ms,
            rv_err_ms,
            fit_ok=fit_ok,
            config=cfg,
            gaussian_seed_mean_m_s=line_mask_gaussian_seed_mean_m_s,
        )
        gaussian_fit = {
            "rv": rv_ms,
            "rv_err": rv_err_ms,
            "params": params,
            "diagnostics": diag,
        }
        bisector_fit: dict | None = None
        if fit_ok and np.isfinite(rv_ms):
            ce = sl.get("ccf_err")
            ccf_err_arg = np.asarray(ce, np.float64) if ce is not None else None
            rv_bi, err_bi, bmeta = _refine_ccf_rv_bisector_after_gaussian_fit(
                v_slot,
                y_slot,
                float(v_step),
                ccf_err=ccf_err_arg,
                gaussian_seed_mean_m_s=float(rv_ms),
            )
            if rv_bi is not None and math.isfinite(float(rv_bi)):
                bisector_fit = {
                    "rv": float(rv_bi),
                    "rv_err": (
                        float(err_bi)
                        if err_bi is not None and math.isfinite(float(err_bi)) and float(err_bi) > 0
                        else float("nan")
                    ),
                    "diagnostics": bmeta if isinstance(bmeta, dict) else {},
                }
        results.append((gaussian_fit, bisector_fit))
    return results


def finalize_ccf_preview_dict(
    order_slots: list[dict],
    all_ccf_rows: list[np.ndarray],
    vel_grid: np.ndarray,
    v_min: float,
    v_max: float,
    v_step: float,
    all_ccf_err_rows: list[np.ndarray] | None = None,
    ccf_line_mask_stored_negated: bool | None = None,
    line_mask_gaussian_seed_mean_m_s: float | None = None,
) -> dict:
    """
    Build the ``_ccf_preview_by_fiber`` structure from per-order CCF 2-D arrays.

    ``order_slots`` entries are typically one slot per line-mask chunk (or one
    per echelle order when a row is a single chunk); this prepends the global
    mean slot (mean over all stacked chunk rows in ``all_ccf_rows``).

    When ``all_ccf_err_rows`` is provided (one stacked array per order, aligned with
    ``all_ccf_rows``), the **mean** slot gets ``ccf_err`` = standard error of the
    column-wise mean CCF (``sqrt(sum σ²)/n``, not ``sqrt(mean(σ²))``) and
    :func:`fit_ccf_rv` uses them as inverse-variance weights.

    Parameters
    ----------
    ccf_line_mask_stored_negated : bool or None, optional
        When not ``None``, forwarded to each slot’s :func:`fit_ccf_rv` call and copied to
        the returned dict as ``"ccf_line_mask_stored_negated"`` (mask-line preview only).
    line_mask_gaussian_seed_mean_m_s : float or None, optional
        When set (typically ``ccf_input_velocity`` / grid center), passed to :func:`fit_ccf_rv`
        as ``gaussian_seed_mean_m_s`` for mask-line stored CCFs so the discrete peak seed is
        taken near the search center instead of a global maximum on a nearly flat curve.
    """
    if not all_ccf_rows:
        out_empty: dict = {
            "v_step": float(v_step),
            "v_min": float(v_min),
            "v_max": float(v_max),
            "slots": [],
        }
        if ccf_line_mask_stored_negated is not None:
            out_empty["ccf_line_mask_stored_negated"] = bool(ccf_line_mask_stored_negated)
        return out_empty
    stacked = np.vstack(all_ccf_rows)
    combined = _nanmean_axis0_ignore_empty_columns(stacked)
    combined_err: np.ndarray | None = None
    if (
        all_ccf_err_rows is not None
        and len(all_ccf_err_rows) == len(order_slots)
        and all(r.size > 0 for r in all_ccf_err_rows)
    ):
        stacked_e = np.vstack(all_ccf_err_rows)
        combined_err = _nan_stderr_of_mean_axis0(stacked_e, stacked)
    ng_mean = (
        max(1, int(np.sum([max(1, int(s.get("n_good", 1))) for s in order_slots])))
        if order_slots
        else 1
    )
    mean_slot = {
        "kind": "mean",
        "order": None,
        "v": np.asarray(vel_grid, dtype=np.float64),
        "ccf": np.asarray(combined, dtype=np.float64),
        "wl_lo": float("nan"),
        "wl_hi": float("nan"),
        "n_good": ng_mean,
    }
    if combined_err is not None:
        mean_slot["ccf_err"] = np.asarray(combined_err, dtype=np.float64)
    slots = [mean_slot] + order_slots
    vs = float(v_step)
    if bool(ccf_line_mask_stored_negated):
        logger.info(
            "CCF preview: finalize_ccf_preview_dict fitting Gaussians n_slots=%d "
            "(mask-line batch Numba)",
            len(slots),
        )
        results = _fit_ccf_preview_slots_line_mask_numba(
            slots,
            vs,
            line_mask_gaussian_seed_mean_m_s=line_mask_gaussian_seed_mean_m_s,
            config=CCF_PREVIEW_SLOT_FIT_CONFIG,
        )
    else:
        n_workers = _ccf_preview_finalize_n_workers(len(slots))
        logger.info(
            "CCF preview: finalize_ccf_preview_dict fitting Gaussians n_slots=%d n_workers=%d "
            "(mean + orders)",
            len(slots),
            n_workers,
        )

        def _run_slot(s: dict) -> tuple[dict, dict | None]:
            return _fit_ccf_preview_slot_worker(
                s,
                vs,
                ccf_line_mask_stored_negated=ccf_line_mask_stored_negated,
                line_mask_gaussian_seed_mean_m_s=line_mask_gaussian_seed_mean_m_s,
            )

        if n_workers <= 1:
            results = [_run_slot(sl) for sl in slots]
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                results = list(ex.map(_run_slot, slots))
    for sl, (gaussian_fit, bisector_fit) in zip(slots, results):
        sl["gaussian_fit"] = gaussian_fit
        if bisector_fit is not None:
            sl["bisector_fit"] = bisector_fit
    logger.info(
        "CCF preview: finalize_ccf_preview_dict Gaussian + bisector fits done n_slots=%d",
        len(slots),
    )
    out: dict = {
        "v_step": float(v_step),
        "v_min": float(v_min),
        "v_max": float(v_max),
        "slots": slots,
    }
    if ccf_line_mask_stored_negated is not None:
        out["ccf_line_mask_stored_negated"] = bool(ccf_line_mask_stored_negated)
    if (
        line_mask_gaussian_seed_mean_m_s is not None
        and math.isfinite(float(line_mask_gaussian_seed_mean_m_s))
    ):
        out["line_mask_gaussian_seed_mean_m_s"] = float(line_mask_gaussian_seed_mean_m_s)
    return out

def build_ccf_preview_dict(
    kind: Literal["numba_flat", "spectra_orders"],
    order_tasks: list[tuple[int, int]],
    v_min: float,
    v_max: float,
    v_step: float,
    order_indices: np.ndarray | None = None,
    n_chunks_per_order: np.ndarray | None = None,
    chunk_start: np.ndarray | None = None,
    all_ccf: np.ndarray | None = None,
    vel_grid: np.ndarray | None = None,
    wave_2d: np.ndarray | None = None,
    wave: np.ndarray | None = None,
    spec: np.ndarray | None = None,
    err: np.ndarray | None = None,
    dq: np.ndarray | None = None,
    do_not_use: int | None = None,
    template_ln: np.ndarray | None = None,
    template_flux: np.ndarray | None = None,
    chunk_width_vel: float | str | None = None,
) -> dict | None:
    """
    Build the stellar-RV CCF preview JSON-like structure for Plotly (per-order slots, mean CCF, Gaussian).

    Parameters
    ----------
    kind : {'numba_flat', 'spectra_orders'}
        Which construction path to use:

        * ``numba_flat`` — consume flattened Numba outputs from
          :func:`process_orders_rvs_numba_parallel` with ``return_ccf=True`` (``all_ccf``,
          ``chunk_start``, ``n_chunks_per_order``, ``order_indices``, ``vel_grid``, ``wave_2d``).
        * ``spectra_orders`` — run :func:`rv_per_chunks` per order in pure Python (slower;
          useful when debugging or avoiding the Numba stack).
    order_tasks : list of tuple
        ``(order_row_index, echelle_order_number)`` for each order included in the preview.
    v_min, v_max, v_step : float
        CCF velocity grid bounds and step (m/s) used for logging and passed through to
        :func:`finalize_ccf_preview_dict` for axis metadata and Gaussian reference curves.
    order_indices, n_chunks_per_order, chunk_start : ndarray, optional
        Required for ``kind='numba_flat'``. Layout matches
        :func:`process_orders_rvs_numba_parallel`: ``chunk_start`` indexes into the
        flattened ``all_ccf`` rows per order block.
    all_ccf : ndarray, optional
        2-D array of CCF rows (chunks × velocity), required for ``numba_flat``.
    vel_grid : ndarray, optional
        1-D velocity samples (m/s), required for ``numba_flat``.
    wave_2d : ndarray, optional
        Shape ``(n_orders, n_pix)`` wavelength grid (µm); required for ``numba_flat`` to
        annotate wavelength span per order slot.
    wave, spec, err, dq : ndarray, optional
        Required for ``spectra_orders``: 2-D extracted-order arrays (same axis 0 as
        ``order_tasks`` row indices).
    do_not_use : int or None, optional
        DQ bitmask; pixels with ``(dq & do_not_use) != 0`` are treated as bad for masking.
    template_ln, template_flux : ndarray, optional
        Full template in ln(micron) and flux for ``spectra_orders``.
    chunk_width_vel : float, str or None, optional
        The chunk width in km/s, or ``"order"``, for :func:`rv_per_chunks` in
        ``spectra_orders`` mode.

    Returns
    -------
    dict or None
        Structure consumed by :mod:`hispecdrp.primitives.stellar_rv.stellar_rv_preview`
        (order slots + aggregated rows + fit metadata), or ``None`` if there is nothing
        to plot (no valid orders, empty CCF, or length mismatch between orders).

    Raises
    ------
    ValueError
        If required arguments for the selected ``kind`` are missing, or ``kind`` is unknown.
    """
    if kind == "numba_flat":
        if (
            order_indices is None
            or n_chunks_per_order is None
            or chunk_start is None
            or all_ccf is None
            or vel_grid is None
            or wave_2d is None
        ):
            raise ValueError(
                "build_ccf_preview_dict(kind='numba_flat') requires order_indices, "
                "n_chunks_per_order, chunk_start, all_ccf, vel_grid, wave_2d"
            )
        if not order_tasks or len(vel_grid) == 0:
            return None
        order_slots: list[dict] = []
        all_rows: list[np.ndarray] = []
        for idx in range(len(order_tasks)):
            oi = int(order_indices[idx])
            order_num = int(order_tasks[idx][1])
            start = int(chunk_start[idx])
            nch = int(n_chunks_per_order[idx])
            block = all_ccf[start : start + nch]
            if block.size == 0:
                continue
            ccf_m = _nanmean_axis0_ignore_empty_columns(np.asarray(block, dtype=np.float64))
            w = wave_2d[oi]
            wl_lo, wl_hi = float(np.nanmin(w)), float(np.nanmax(w))
            order_slots.append(
                {
                    "kind": "order",
                    "order": order_num,
                    "v": np.asarray(vel_grid, dtype=np.float64),
                    "ccf": np.asarray(ccf_m, dtype=np.float64),
                    "wl_lo": wl_lo,
                    "wl_hi": wl_hi,
                }
            )
            all_rows.append(block)
        if not order_slots:
            return None
        logger.info(
            "CCF preview: build_ccf_preview_dict numba_flat n_orders=%d (mean CCF + finalize)",
            len(order_slots),
        )
        return finalize_ccf_preview_dict(order_slots, all_rows, vel_grid, v_min, v_max, v_step)

    if kind == "spectra_orders":
        if (
            wave is None
            or spec is None
            or err is None
            or dq is None
            or do_not_use is None
            or template_ln is None
            or template_flux is None
            or chunk_width_vel is None
        ):
            raise ValueError(
                "build_ccf_preview_dict(kind='spectra_orders') requires wave, spec, err, dq, "
                "do_not_use, template_ln, template_flux, chunk_width_vel"
            )
        if not order_tasks:
            return None
        logger.info(
            "CCF preview: build_ccf_preview_dict spectra_orders n_order_tasks=%d "
            "chunk_width_vel=%s vel_grid=[%.0f, %.0f] m/s step=%.1f",
            len(order_tasks),
            chunk_width_vel,
            v_min,
            v_max,
            v_step,
        )
        order_slots_so: list[dict] = []
        all_rows_so: list[np.ndarray] = []
        vel_grid_ref = None
        for oi, order in order_tasks:
            w = np.asarray(wave[oi], dtype=np.float64)
            s = np.asarray(spec[oi], dtype=np.float64).copy()
            e = np.asarray(err[oi] if err.ndim >= 2 else err, dtype=np.float64)
            d = np.asarray(dq[oi] if dq.ndim >= 2 else dq, dtype=np.uint32)
            mask = (d & do_not_use) != 0
            w_min, w_max = np.nanmin(w), np.nanmax(w)
            ln_min, ln_max = np.log(w_min), np.log(w_max)
            in_range = (template_ln >= ln_min - 0.01) & (template_ln <= ln_max + 0.01)
            if np.sum(in_range) < 20:
                continue
            t_ln = template_ln[in_range]
            t_flux = template_flux[in_range]
            _rvs, _rv_errs, _centers, vel_grid_o, ccf_2d = rv_per_chunks(
                w,
                s,
                e,
                mask,
                t_ln,
                t_flux,
                chunk_width_vel,
                v_min=v_min,
                v_max=v_max,
                v_step=v_step,
                return_ccf=True,
            )
            if vel_grid_ref is None:
                vel_grid_ref = vel_grid_o
            elif vel_grid_ref.shape != vel_grid_o.shape or not np.allclose(vel_grid_ref, vel_grid_o):
                continue
            ccf_m = _nanmean_axis0_ignore_empty_columns(np.asarray(ccf_2d, dtype=np.float64))
            order_slots_so.append(
                {
                    "kind": "order",
                    "order": int(order),
                    "v": np.asarray(vel_grid_o, dtype=np.float64),
                    "ccf": np.asarray(ccf_m, dtype=np.float64),
                    "wl_lo": float(np.nanmin(w)),
                    "wl_hi": float(np.nanmax(w)),
                }
            )
            all_rows_so.append(ccf_2d)
        if not order_slots_so or vel_grid_ref is None:
            logger.info(
                "CCF preview: build_ccf_preview_dict spectra_orders no valid orders after CCF pass"
            )
            return None
        logger.info(
            "CCF preview: build_ccf_preview_dict spectra_orders built %d order slots; finalize",
            len(order_slots_so),
        )
        return finalize_ccf_preview_dict(
            order_slots_so, all_rows_so, vel_grid_ref, v_min, v_max, v_step
        )

    raise ValueError(f"unknown build_ccf_preview_dict kind: {kind!r}")


# =============================================================================
# Continuum normalization (optional pre-step before CCF on extracted orders)
# =============================================================================


def continuum_normalize(
    flux: np.ndarray,
    wavelength: np.ndarray | None = None,
    lowpass_window: int | None = None,
    poly_order: int | None = None,
) -> np.ndarray:
    """
    Divide flux by an estimated continuum (median filter and/or polynomial).

    Used optionally before CCF in :func:`process_one_order_rvs` so line depths are
    less sensitive to slow spectral slope.

    Parameters
    ----------
    flux : np.ndarray
        1-D flux.
    wavelength : np.ndarray or None, optional
        Abscissa for polynomial continuum; if None, pixel index is used.
    lowpass_window : int or None, optional
        Odd median-filter window; even values are incremented. None skips filtering.
    poly_order : int or None, optional
        If set, fit continuum as a polynomial of this order (after median step if any).

    Returns
    -------
    np.ndarray
        ``flux / continuum``, same shape as ``flux``.

    Notes
    -----
    If both ``lowpass_window`` and ``poly_order`` are None, returns ``flux`` unchanged.
    """
    flux = np.asarray(flux, dtype=np.float64)
    n = len(flux)
    if n == 0 or (lowpass_window is None and poly_order is None):
        return flux
    x = np.asarray(wavelength, dtype=np.float64) if wavelength is not None else np.arange(n, dtype=np.float64)
    if len(x) != n:
        x = np.arange(n, dtype=np.float64)

    continuum = np.full_like(flux, np.nan)
    if lowpass_window is not None and lowpass_window > 0:
        w = int(lowpass_window)
        if w % 2 == 0:
            w += 1
        w = min(w, n)
        if w >= 3:
            continuum = median_filter(flux, size=w, mode="nearest")
        else:
            continuum = np.where(np.isfinite(flux), flux, np.nan)
    else:
        continuum = np.where(np.isfinite(flux), flux, np.nan)

    if poly_order is not None and poly_order >= 0:
        ok = np.isfinite(x) & np.isfinite(continuum) & (continuum > 0)
        if np.sum(ok) > max(poly_order + 1, 5):
            try:
                p = np.polyfit(x[ok], continuum[ok], poly_order)
                continuum = np.polyval(p, x)
            except Exception:
                pass

    continuum = np.maximum(continuum, 1e-30)
    return np.where(np.isfinite(flux) & np.isfinite(continuum), flux / continuum, flux)


# =============================================================================
# Masked log-λ template CCF (single order or chunk): weighted covariance + Gaussian fit
# =============================================================================


def _ln_lam(wave: np.ndarray) -> np.ndarray:
    """Natural log of wavelength (micron → log micron). Internal helper."""
    return np.log(np.asarray(wave, dtype=np.float64))




def _ccf_weighted_covariance_scan(
    ln_lam: np.ndarray,
    spec: np.ndarray,
    spec_err: np.ndarray,
    good: np.ndarray,
    template_ln: np.ndarray,
    template_flux: np.ndarray,
    vel_grid: np.ndarray,
    vel_bc: float = 0.0,
) -> np.ndarray:
    """Python CCF(v); same statistic as ``_ccf_chunk_ccf_numba`` (fallback when Numba off)."""
    ccf = np.zeros_like(vel_grid, dtype=np.float64)
    zb1 = 1.0 + vel_bc / C_M_S
    if zb1 <= 0.0:
        zb1 = 1.0
    for i, v in enumerate(vel_grid):
        delta_ln = math.log((1.0 + float(v) / C_M_S) / zb1)
        t_at_data = np.interp(
            ln_lam,
            template_ln + delta_ln,
            template_flux,
            left=0.0,
            right=0.0,
        )
        use = good & np.isfinite(t_at_data) & (t_at_data != 0)
        if np.sum(use) < 5:
            ccf[i] = np.nan
            continue
        d = spec[use]
        t = t_at_data[use]
        w = 1.0 / np.maximum(spec_err[use] ** 2, 1e-30)
        d_norm = d - np.average(d, weights=w)
        t_norm = t - np.average(t, weights=w)
        ccf[i] = np.average(d_norm * t_norm, weights=w)
    return ccf


def _masked_ccf_rv_core(
    wave: np.ndarray,
    spec: np.ndarray,
    spec_err: np.ndarray,
    mask: np.ndarray,
    template_ln: np.ndarray,
    template_flux: np.ndarray,
    v_min: float,
    v_max: float,
    v_step: float,
    diagnostics: bool,
    vel_grid: np.ndarray | None = None,
    vel_bc: float = 0.0,
    min_good_pixels: int = 10,
) -> tuple[float, float, np.ndarray, np.ndarray, dict | None]:
    """
    Single CCF build + fit; optionally build diagnostics dict (no duplicate CCF work).

    Returns
    -------
    rv, rv_err, vel_grid, ccf, diagnostics_or_none
    """
    good = ~mask & np.isfinite(spec) & np.isfinite(spec_err) & (spec_err > 0)
    n_good = int(np.sum(good))
    wl_min = float(np.nanmin(wave))
    wl_max = float(np.nanmax(wave))
    spec_mean = float(np.nanmean(spec[good])) if n_good > 0 else np.nan
    spec_std = float(np.nanstd(spec[good])) if n_good > 1 else 0.0
    empty_diag = {
        "ccf_max": np.nan,
        "ccf_min": np.nan,
        "n_good": n_good,
        "n_use_at_peak": 0,
        "spec_mean": spec_mean,
        "spec_std": spec_std,
        "template_mean_at_peak": np.nan,
        "template_std_at_peak": np.nan,
        "wl_min": wl_min,
        "wl_max": wl_max,
    }

    if vel_grid is not None:
        vel_grid = np.asarray(vel_grid, dtype=np.float64).ravel()
    else:
        vel_grid = _make_velocity_grid(v_min, v_max, v_step)
    mg = int(min_good_pixels)
    if n_good < mg:
        nan_ccf = np.full_like(vel_grid, np.nan)
        if diagnostics:
            return np.nan, np.nan, vel_grid, nan_ccf, empty_diag
        return np.nan, np.nan, vel_grid, nan_ccf, None

    ln_lam = _ln_lam(wave)
    ccf = np.full(len(vel_grid), np.nan, dtype=np.float64)
    v_step_fit = float(vel_grid[1] - vel_grid[0])
    if (
        len(vel_grid) >= 2
        and np.allclose(np.diff(vel_grid), vel_grid[1] - vel_grid[0], rtol=1e-5, atol=1e-3)
    ):
        _ccf_chunk_ccf_numba(
            ln_lam,
            spec,
            spec_err,
            good,
            template_ln,
            template_flux,
            float(vel_grid[0]),
            float(vel_grid[-1]),
            float(vel_grid[1] - vel_grid[0]),
            ccf,
            mg,
            float(vel_bc),
        )
    else:
        ccf[:] = _ccf_weighted_covariance_scan(
            ln_lam,
            spec,
            spec_err,
            good,
            template_ln,
            template_flux,
            vel_grid,
            vel_bc=vel_bc,
        )
    if not np.any(np.isfinite(ccf)):
        if diagnostics:
            return np.nan, np.nan, vel_grid, ccf, empty_diag
        return np.nan, np.nan, vel_grid, ccf, None

    rv, rv_err = _ccf_rv_from_ccf(
        vel_grid,
        ccf,
        v_step_fit,
        n_good,
        min_good_pixels=mg,
    )
    diag_out: dict | None = None
    if diagnostics:
        ccf_max = float(np.nanmax(ccf))
        ccf_min = float(np.nanmin(ccf))
        zb1 = 1.0 + vel_bc / C_M_S
        if zb1 <= 0.0:
            zb1 = 1.0
        delta_ln_peak = math.log((1.0 + float(rv) / C_M_S) / zb1)
        template_ln_shifted = template_ln + delta_ln_peak
        t_at_data = np.interp(
            ln_lam, template_ln_shifted, template_flux, left=0.0, right=0.0
        )
        use_peak = good & np.isfinite(t_at_data) & (t_at_data != 0)
        n_use_at_peak = int(np.sum(use_peak))
        t_mean = float(np.mean(t_at_data[use_peak])) if n_use_at_peak > 0 else np.nan
        t_std = float(np.std(t_at_data[use_peak])) if n_use_at_peak > 1 else 0.0
        diag_out = {
            "ccf_max": ccf_max,
            "ccf_min": ccf_min,
            "n_good": n_good,
            "n_use_at_peak": n_use_at_peak,
            "spec_mean": spec_mean,
            "spec_std": spec_std,
            "template_mean_at_peak": t_mean,
            "template_std_at_peak": t_std,
            "wl_min": wl_min,
            "wl_max": wl_max,
        }
    return rv, rv_err, vel_grid, ccf, diag_out


def masked_ccf_rv(
    wave: np.ndarray,
    spec: np.ndarray,
    spec_err: np.ndarray,
    mask: np.ndarray,
    template_ln: np.ndarray,
    template_flux: np.ndarray,
    v_min: float = -500000.0,
    v_max: float = 500000.0,
    v_step: float = 500.0,
    vel_grid: np.ndarray | None = None,
    vel_bc: float = 0.0,
    min_good_pixels: int = 10,
    return_ccf: bool = False,
    diagnostics: bool = False,
) -> (
    tuple[float, float]
    | tuple[float, float, np.ndarray, np.ndarray]
    | tuple[float, float, dict]
    | tuple[float, float, np.ndarray, np.ndarray, dict]
):
    """
    Radial velocity from a single masked spectrum via log-λ CCF and Gaussian peak fit.

    Builds a weighted covariance CCF on a velocity grid, then calls
    :func:`fit_ccf_rv` (sub-grid RV); on failure uses the grid peak and a
    HWHM-based error.

    Parameters
    ----------
    wave : np.ndarray
        Wavelength per pixel, micron.
    spec, spec_err : np.ndarray
        Flux and uncertainty.
    mask : np.ndarray
        Boolean bad-pixel mask; **``True`` excludes** the pixel from the weighted CCF.
    template_ln, template_flux : np.ndarray
        Stellar template sampled on **natural log wavelength** (ln µm) and flux, covering
        the observed wavelength interval.
    v_min, v_max, v_step : float, optional
        Uniform CCF velocity range and step (m/s) when ``vel_grid`` is not passed. Ignored
        if ``vel_grid`` is given.
    vel_grid : np.ndarray or None, optional
        Explicit velocity samples (m/s), e.g. from :func:`_make_velocity_grid`.
        When passed, ``v_min`` / ``v_max`` / ``v_step`` are not used to build the grid.
    vel_bc : float, optional
        Barycentric velocity (m/s) in the template :math:`\\ln\\lambda` shift (see
        :func:`_ccf_chunk_ccf_numba`).
    min_good_pixels : int, optional
        Minimum good pixels required before building the CCF and fitting.

    Returns
    -------
    tuple
        * Default: ``(rv, rv_err)`` with RV and uncertainty (m/s).
        * ``return_ccf=True``: ``(rv, rv_err, vel_grid, ccf)``.
        * ``diagnostics=True``: ``(rv, rv_err, diagnostics)``.
        * Both flags: ``(rv, rv_err, vel_grid, ccf, diagnostics)``.

    Notes
    -----
    Calls :func:`fit_ccf_rv` for sub-grid Gaussian RV when the weighted CCF is valid;
    otherwise falls back to the discrete peak with a HWHM-style error estimate.

    See Also
    --------
    rv_per_chunks : Per-chunk CCFs along an order.
    """
    rv, rv_err, vg, ccf, diag = _masked_ccf_rv_core(
        wave,
        spec,
        spec_err,
        mask,
        template_ln,
        template_flux,
        v_min,
        v_max,
        v_step,
        diagnostics=diagnostics,
        vel_grid=vel_grid,
        vel_bc=vel_bc,
        min_good_pixels=int(min_good_pixels),
    )
    if return_ccf and diagnostics:
        assert diag is not None
        return rv, rv_err, vg, ccf, diag
    if return_ccf:
        return rv, rv_err, vg, ccf
    if diagnostics:
        assert diag is not None
        return rv, rv_err, diag
    return rv, rv_err


# =============================================================================
# Split spectrum into wavelength chunks; each chunk → masked_ccf_rv
# =============================================================================


def rv_per_chunks(
    wave: np.ndarray,
    spec: np.ndarray,
    spec_err: np.ndarray,
    mask: np.ndarray,
    template_ln: np.ndarray,
    template_flux: np.ndarray,
    chunk_width_vel: float | str,
    v_min: float = -500000.0,
    v_max: float = 500000.0,
    v_step: float = 500.0,
    return_ccf: bool = False,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
):
    """
    Split one echelle spectrum into wavelength chunks; one RV per chunk.

    Each chunk with at least 20 finite pixels uses :func:`_masked_ccf_rv_core` once
    (Numba CCF when available). Chunks with fewer valid pixels are left as NaN RVs.

    Parameters
    ----------
    wave : np.ndarray
        1-D wavelength samples (µm), same length as ``spec``.
    spec, spec_err : np.ndarray
        Flux and per-pixel uncertainty.
    mask : np.ndarray
        Boolean; **``True`` excludes** pixels from the CCF (same convention as
        :func:`masked_ccf_rv`).
    template_ln, template_flux : np.ndarray
        Template on ln(µm) and flux, covering the order’s wavelength span.
    chunk_width_vel : float or str
        The largest chunk width in km/s, or ``"order"`` for the whole order; the chunk count
        comes from :func:`get_order_chunk_count`.
    v_min, v_max, v_step : float, optional
        Uniform velocity grid (m/s) for the CCF inside each chunk.
    return_ccf : bool, optional
        If ``True``, also return ``vel_grid`` and a 2-D array ``ccf_2d`` with shape
        ``(n_chunk, n_vel)`` (NaN rows where a chunk did not run).

    Returns
    -------
    rvs, rv_errs, chunk_centers : np.ndarray
        Per-chunk RV (m/s), uncertainty (m/s), and chunk center wavelength (µm).
    vel_grid, ccf_2d : np.ndarray, optional
        Returned only when ``return_ccf=True``: shared velocity axis and stacked CCF rows.

    See Also
    --------
    masked_ccf_rv : Single-spectrum masked CCF on one segment.
    """
    w_min, w_max = np.nanmin(wave), np.nanmax(wave)
    span = float(w_max - w_min)
    n_chunk = get_order_chunk_count(float(w_min), float(w_max), chunk_width_vel)
    rvs = np.full(n_chunk, np.nan, dtype=np.float64)
    rv_errs = np.full(n_chunk, np.nan, dtype=np.float64)
    vel_grid = _make_velocity_grid(v_min, v_max, v_step)
    ccf_2d = (
        np.full((n_chunk, len(vel_grid)), np.nan, dtype=np.float64) if return_ccf else None
    )
    chunk_centers = np.full(n_chunk, np.nan, dtype=np.float64)

    for k in range(n_chunk):
        lam_lo = w_min + k * span / n_chunk
        lam_hi = w_min + (k + 1) * span / n_chunk
        if k == n_chunk - 1:
            in_chunk = (wave >= lam_lo) & (wave <= lam_hi)
        else:
            in_chunk = (wave >= lam_lo) & (wave < lam_hi)
        chunk_centers[k] = 0.5 * (lam_lo + lam_hi)
        if np.sum(in_chunk) < 20:
            continue
        rv, rv_err, vg, ccf, _ = _masked_ccf_rv_core(
            wave[in_chunk],
            spec[in_chunk],
            spec_err[in_chunk],
            mask[in_chunk],
            template_ln,
            template_flux,
            v_min,
            v_max,
            v_step,
            diagnostics=False,
        )
        rvs[k] = rv
        rv_errs[k] = rv_err
        if return_ccf and ccf_2d is not None and vg.shape == vel_grid.shape and np.allclose(vg, vel_grid):
            ccf_2d[k, :] = ccf

    if return_ccf:
        assert ccf_2d is not None
        return rvs, rv_errs, chunk_centers, vel_grid, ccf_2d
    return rvs, rv_errs, chunk_centers


# =============================================================================
# Single-order helper + multi-chunk CCF export (preview / diagnostics)
# =============================================================================


def process_one_order_rvs(
    wave: np.ndarray,
    spec: np.ndarray,
    spec_err: np.ndarray,
    dq: np.ndarray,
    do_not_use: int,
    template_ln: np.ndarray,
    template_flux: np.ndarray,
    chunk_width_vel: float | str,
    vel_grid: np.ndarray,
    do_continuum_normalize: bool = False,
    continuum_lowpass_window: int | None = None,
    continuum_poly_order: int | None = None,
    return_ccf: bool = False,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
):
    """
    One echelle order: clip template, optional continuum norm, chunk RVs.

    Serial-friendly (picklable) path used when not using the Numba multi-order
    driver.  Returns empty arrays if the template has fewer than 20 points in the
    order wavelength range. Otherwise delegates to :func:`process_orders_rvs_numba_parallel`
    on this one order.

    Parameters
    ----------
    wave, spec, spec_err : np.ndarray
        1-D wavelength (micron), flux, uncertainty.
    dq : np.ndarray, uint32
        Data quality; pixels with ``(dq & do_not_use) != 0`` are masked.
    do_not_use : int
        DQ bitmask for bad pixels.
    template_ln, template_flux : np.ndarray
        Full-template arrays (log micron, flux).
    chunk_width_vel : float or str
        The largest chunk width in km/s, or ``"order"`` for the whole order.
    do_continuum_normalize : bool, optional
        If True and a continuum option is set, normalize flux before CCF.
    continuum_lowpass_window, continuum_poly_order : int or None, optional
        Passed to :func:`continuum_normalize`.
    return_ccf : bool, optional
        If True, also return ``vel_grid`` and per-chunk CCF ``ccf_2d``.
    vel_grid : np.ndarray
        The uniform velocity grid of the CCF in m/s, from :func:`_make_velocity_grid`.

    Returns
    -------
    rvs : np.ndarray
        Per-chunk RV (m/s).
    rv_errs : np.ndarray
        Per-chunk uncertainties (m/s).
    chunk_centers : np.ndarray
        Chunk center wavelengths (micron).
    vel_grid, ccf_2d : np.ndarray, optional
        Returned only when ``return_ccf`` is True.

    See Also
    --------
    process_orders_rvs_numba_parallel : Faster path for many orders at once.
    """
    w = np.asarray(wave, dtype=np.float64)
    s = np.asarray(spec, dtype=np.float64).copy()
    e = np.asarray(spec_err, dtype=np.float64)
    mask = (np.asarray(dq, dtype=np.uint32) & do_not_use) != 0

    if do_continuum_normalize and (continuum_lowpass_window is not None or continuum_poly_order is not None):
        s = continuum_normalize(
            s,
            wavelength=w,
            lowpass_window=continuum_lowpass_window,
            poly_order=continuum_poly_order,
        )

    w_min, w_max = np.nanmin(w), np.nanmax(w)
    ln_min, ln_max = np.log(w_min), np.log(w_max)
    in_range = (template_ln >= ln_min - 0.01) & (template_ln <= ln_max + 0.01)
    if np.sum(in_range) < 20:
        empty3 = (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )
        if return_ccf:
            return empty3 + (vel_grid, np.zeros((0, len(vel_grid)), dtype=np.float64))
        return empty3

    t_ln = template_ln[in_range]
    t_flux = template_flux[in_range]

    dq_1d = np.where(mask, np.uint32(do_not_use), np.uint32(0))
    out = process_orders_rvs_numba_parallel(
        w.reshape(1, -1),
        s.reshape(1, -1),
        e.reshape(1, -1),
        dq_1d.reshape(1, -1),
        do_not_use,
        t_ln,
        t_flux,
        chunk_width_vel,
        [(0, 0)],
        max_cores=1,
        return_ccf=return_ccf,
        vel_grid=vel_grid,
    )
    if return_ccf:
        arv, are, awl, accf, vg, ang, _nc, _cs, _oi = out
        return arv, are, awl, vg, accf
    arv, are, awl, _nc, _cs = out
    return arv, are, awl


# =============================================================================
# Mask-shift line CCF (LineMask)
# =============================================================================

@njit(cache=True)
def _linear_interp_sorted_1d(xq: float, x: np.ndarray, y: np.ndarray, n: int) -> float:
    """
    Linear interpolation on sorted ``x[:n]`` (ascending); clamps outside range.

    **Obsolete.** Nothing in the DRP calls it.
    """
    if n <= 0:
        return np.nan
    if xq <= x[0]:
        return float(y[0])
    if xq >= x[n - 1]:
        return float(y[n - 1])
    i = int(np.searchsorted(x, xq, side="right"))
    i0 = i - 1
    i1 = i0 + 1
    if i1 >= n:
        return float(y[n - 1])
    x0 = float(x[i0])
    x1 = float(x[i1])
    if x1 <= x0:
        return float(y[i0])
    t = (xq - x0) / (x1 - x0)
    return (1.0 - t) * float(y[i0]) + t * float(y[i1])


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
        Numba thread count cap for chunk-parallel CCF evaluation and the
        Numba-parallel Gaussian centroid batch
        (:func:`~hispecdrp.utils.parallelization_utils.numba_thread_scope` around
        :func:`_calc_mask_ccf_chunks_numba` / :func:`~hispecdrp.primitives.utils.ccf.ccf_gauss_fit_numba.fit_ccf_rv_rows_numba`).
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

