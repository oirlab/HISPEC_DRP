"""
Lanczos interpolation of sampled spectra, and Doppler painting of spectra with it.

The interpolation runs in pixel-index space on a sorted wavelength grid, so it handles mildly
irregular spacing. An order of ``1`` is linear interpolation, and an order ``a >= 2`` uses the
Lanczos-*a* windowed sinc, renormalized near the edges of the grid. The line-mask CCF in
:mod:`~hispecdrp.primitives.utils.ccf.ccf_utils` and the Doppler paint below use the same kernel.
"""
from __future__ import annotations

import math

import numpy as np

from ...utils.parallelization_utils import njit
from .spectral_utils import doppler_shift_wave

__all__ = [
    "MAX_LANCZOS_ORDER",
    "doppler_paint_lagrange",
    "doppler_paint_lanczos",
    "evaluate_lanczos_kernel",
    "get_fractional_pixel_index",
    "get_lanczos_weights",
    "interpolate_lanczos",
    "interpolate_lanczos_with_variance",
    "prepare_template_for_doppler_paint",
    "template_min_resolution_for_doppler_paint",
]

# The largest Lanczos order *a*; the stencil spans up to ``2*a`` pixels.
MAX_LANCZOS_ORDER = 8

# Minimum R and per-pixel samples for Doppler paint (template densification).
_DEFAULT_DOPPLER_PAINT_RESOLUTION_FLOOR = 3.0e5
_DEFAULT_DOPPLER_PAINT_SAMPLES_PER_PIXEL = 8.0
_DEFAULT_DOPPLER_PAINT_RESOLUTION_CEILING = 1.0e7


@njit(cache=True, inline="always")
def _normalized_sinc(x: float) -> float:
    """Returns ``sin(πx)/(πx)``, with ``sinc(0)=1``."""
    if x == 0.0:
        return 1.0
    pix = math.pi * x
    return math.sin(pix) / pix


@njit(cache=True, inline="always")
def evaluate_lanczos_kernel(x: float, a: float) -> float:
    """Returns the Lanczos-*a* kernel ``sinc(x) sinc(x/a)`` for ``|x| < a``, and 0 outside."""
    ax = abs(x)
    if ax >= a:
        return 0.0
    if ax == 0.0:
        return 1.0
    return _normalized_sinc(x) * _normalized_sinc(x / a)


@njit(cache=True, inline="always")
def get_fractional_pixel_index(xq: float, x: np.ndarray, n: int) -> float:
    """
    Returns the continuous pixel index of ``xq`` on the sorted abscissae ``x[:n]``.

    The index is linear in wavelength between neighboring samples, which handles mildly
    irregular wavelength spacing while the kernel is applied in pixel index.
    """
    j = int(np.searchsorted(x, xq, side="right")) - 1
    if j < 0:
        j = 0
    if j >= n - 1:
        j = n - 2
    x0 = float(x[j])
    x1 = float(x[j + 1])
    dx = x1 - x0
    if dx == 0.0:
        return float(j)
    return float(j) + (xq - x0) / dx


@njit(cache=True)
def interpolate_lanczos(
    xq: float,
    x: np.ndarray,
    y: np.ndarray,
    n: int,
    order: int,
) -> float:
    """
    Interpolates ``y`` at ``xq`` on the ascending samples ``x[:n]``.

    An ``order`` of ``1`` interpolates linearly between the bracketing samples. An ``order``
    of 2 or more uses the Lanczos-*a* windowed sinc in pixel-index space with ``a = order``,
    renormalizing the truncated kernel near the edges. The order is clamped to
    ``[1, MAX_LANCZOS_ORDER]``, and ``xq`` outside ``[x[0], x[n-1]]`` returns the end sample.
    """
    if n <= 0:
        return np.nan
    if n == 1:
        return float(y[0])

    o = int(order)
    if o < 1:
        o = 1
    if o > MAX_LANCZOS_ORDER:
        o = MAX_LANCZOS_ORDER

    if xq <= float(x[0]):
        return float(y[0])
    if xq >= float(x[n - 1]):
        return float(y[n - 1])

    if o == 1:
        j = int(np.searchsorted(x, xq, side="right")) - 1
        if j < 0:
            j = 0
        if j >= n - 1:
            j = n - 2
        x0 = float(x[j])
        x1 = float(x[j + 1])
        dx = x1 - x0
        if dx == 0.0:
            return float(y[j])
        t = (xq - x0) / dx
        return (1.0 - t) * float(y[j]) + t * float(y[j + 1])

    a = float(o)
    pf = get_fractional_pixel_index(xq, x, n)
    i0 = int(math.floor(pf)) - o + 1
    i1 = int(math.floor(pf)) + o
    if i0 < 0:
        i0 = 0
    if i1 > n - 1:
        i1 = n - 1
    acc = 0.0
    wsum = 0.0
    for i in range(i0, i1 + 1):
        w = evaluate_lanczos_kernel(pf - float(i), a)
        if w == 0.0:
            continue
        acc += w * float(y[i])
        wsum += w
    if wsum == 0.0:
        j = int(math.floor(pf + 0.5))
        if j < 0:
            j = 0
        if j > n - 1:
            j = n - 1
        return float(y[j])
    return acc / wsum


@njit(cache=True)
def interpolate_lanczos_with_variance(
    xq: float,
    x: np.ndarray,
    y: np.ndarray,
    e_sig: np.ndarray,
    n: int,
    order: int,
) -> tuple[float, float]:
    """
    Interpolates ``y`` at ``xq`` and propagates the per-pixel uncertainties ``e_sig`` to a variance.

    It uses the same stencil and weights as :func:`interpolate_lanczos` and returns
    ``(ŷ, Σ_m w_m² e_sig[m]²)``. At the clamped ends it returns the end sample and its
    ``e_sig²``. It returns ``(nan, nan)`` when any ``e_sig`` in the stencil is non-finite or
    not positive.
    """
    if n <= 0:
        return np.nan, np.nan
    if n == 1:
        es = float(e_sig[0])
        if not np.isfinite(es) or es <= 0.0:
            return np.nan, np.nan
        return float(y[0]), es * es

    o = int(order)
    if o < 1:
        o = 1
    if o > MAX_LANCZOS_ORDER:
        o = MAX_LANCZOS_ORDER

    if xq <= float(x[0]):
        es = float(e_sig[0])
        if not np.isfinite(es) or es <= 0.0:
            return np.nan, np.nan
        return float(y[0]), es * es
    if xq >= float(x[n - 1]):
        es = float(e_sig[n - 1])
        if not np.isfinite(es) or es <= 0.0:
            return np.nan, np.nan
        return float(y[n - 1]), es * es

    if o == 1:
        j = int(np.searchsorted(x, xq, side="right")) - 1
        if j < 0:
            j = 0
        if j >= n - 1:
            j = n - 2
        es0 = float(e_sig[j])
        es1 = float(e_sig[j + 1])
        if (not np.isfinite(es0) or es0 <= 0.0) or (
            not np.isfinite(es1) or es1 <= 0.0
        ):
            return np.nan, np.nan
        x0 = float(x[j])
        x1 = float(x[j + 1])
        dx = x1 - x0
        if dx == 0.0:
            return float(y[j]), es0 * es0
        t = (xq - x0) / dx
        w0 = 1.0 - t
        w1 = t
        yhat = w0 * float(y[j]) + w1 * float(y[j + 1])
        return yhat, w0 * w0 * es0 * es0 + w1 * w1 * es1 * es1

    a = float(o)
    pf = get_fractional_pixel_index(xq, x, n)
    i0 = int(math.floor(pf)) - o + 1
    i1 = int(math.floor(pf)) + o
    if i0 < 0:
        i0 = 0
    if i1 > n - 1:
        i1 = n - 1
    wsum = 0.0
    for i in range(i0, i1 + 1):
        w = evaluate_lanczos_kernel(pf - float(i), a)
        wsum += w
    if wsum == 0.0:
        return np.nan, np.nan
    acc_y = 0.0
    acc_var = 0.0
    for i in range(i0, i1 + 1):
        es_m = float(e_sig[i])
        if not np.isfinite(es_m) or es_m <= 0.0:
            return np.nan, np.nan
        wn = evaluate_lanczos_kernel(pf - float(i), a) / wsum
        acc_y += wn * float(y[i])
        acc_var += wn * wn * es_m * es_m
    return acc_y, acc_var


@njit(cache=True)
def get_lanczos_weights(
    xq: float,
    x: np.ndarray,
    n: int,
    order: int,
    out_L: np.ndarray,
) -> tuple[int, int]:
    """
    Writes the interpolation weights of :func:`interpolate_lanczos` at ``xq`` into ``out_L`` and returns their pixel range.

    The weights are linear for ``order == 1`` and renormalized Lanczos-*a* weights with
    ``a = order`` otherwise. They go in ``out_L[0:k]``, and the function returns ``(s, k)``
    for the pixel indices ``s … s+k-1``. At the clamped ends the stencil is one point with
    ``out_L[0] = 1``. It returns ``(-1, 0)`` when the weights cannot be formed.
    """
    if n <= 0:
        return -1, 0
    if n == 1:
        out_L[0] = 1.0
        return 0, 1

    o = int(order)
    if o < 1:
        o = 1
    if o > MAX_LANCZOS_ORDER:
        o = MAX_LANCZOS_ORDER

    if xq <= float(x[0]):
        out_L[0] = 1.0
        return 0, 1
    if xq >= float(x[n - 1]):
        out_L[0] = 1.0
        return n - 1, 1

    if o == 1:
        j = int(np.searchsorted(x, xq, side="right")) - 1
        if j < 0:
            j = 0
        if j >= n - 1:
            j = n - 2
        x0 = float(x[j])
        x1 = float(x[j + 1])
        dx = x1 - x0
        if dx == 0.0:
            out_L[0] = 1.0
            return j, 1
        t = (xq - x0) / dx
        out_L[0] = 1.0 - t
        out_L[1] = t
        return j, 2

    a = float(o)
    pf = get_fractional_pixel_index(xq, x, n)
    i0 = int(math.floor(pf)) - o + 1
    i1 = int(math.floor(pf)) + o
    if i0 < 0:
        i0 = 0
    if i1 > n - 1:
        i1 = n - 1
    k = i1 - i0 + 1
    if k <= 0 or k > out_L.shape[0]:
        return -1, 0
    wsum = 0.0
    for m in range(k):
        w = evaluate_lanczos_kernel(pf - float(i0 + m), a)
        out_L[m] = w
        wsum += w
    if wsum == 0.0:
        return -1, 0
    inv = 1.0 / wsum
    for m in range(k):
        out_L[m] *= inv
    return i0, k


def template_min_resolution_for_doppler_paint(
    wave_obs_um: np.ndarray,
    *,
    samples_per_pixel: float = _DEFAULT_DOPPLER_PAINT_SAMPLES_PER_PIXEL,
    resolution_floor: float = _DEFAULT_DOPPLER_PAINT_RESOLUTION_FLOOR,
    resolution_ceiling: float = _DEFAULT_DOPPLER_PAINT_RESOLUTION_CEILING,
) -> float:
    """
    Returns the minimum template resolving power ``R = λ / Δλ`` needed to Doppler paint onto ``wave_obs_um``.

    The template needs at least ``samples_per_pixel`` rest-frame knots across one median
    observed pixel of ``wave_obs_um``. BT-Settl in the BSPEC band is often already
    ``R > 3e5`` but can still be undersampled for cm/s Doppler paint when only about one
    native knot falls inside a BSPEC pixel (about 500 m/s wide).

    Parameters
    ----------
    wave_obs_um
        The observed wavelength grid (µm), typically one echelle order of the instrument
        wavelength solution. It may increase or decrease with pixel index.
    samples_per_pixel
        The target number of template samples per observed pixel (default ``8``).
    resolution_floor, resolution_ceiling
        The bounds that the returned ``R`` is clamped to.

    Returns
    -------
    float
        The resolving power to pass to :func:`prepare_template_for_doppler_paint` or
        ``simulate_rate_map._upsample_spectrum``.
    """
    w = np.asarray(wave_obs_um, dtype=np.float64).ravel()
    if w.size < 2:
        return float(resolution_floor)
    dlam_pix = float(np.median(np.abs(np.diff(w))))
    lam_mid = float(np.median(w))
    if dlam_pix <= 0.0 or lam_mid <= 0.0 or not np.isfinite(dlam_pix):
        return float(resolution_floor)
    spp = float(samples_per_pixel)
    if spp < 1.0:
        spp = 1.0
    dlam_target = dlam_pix / spp
    r_req = lam_mid / dlam_target
    return float(np.clip(r_req, float(resolution_floor), float(resolution_ceiling)))


def prepare_template_for_doppler_paint(
    wave_rest_um: np.ndarray,
    flux_rest: np.ndarray,
    wave_obs_um: np.ndarray,
    *,
    samples_per_pixel: float = _DEFAULT_DOPPLER_PAINT_SAMPLES_PER_PIXEL,
    resolution_floor: float = _DEFAULT_DOPPLER_PAINT_RESOLUTION_FLOOR,
    resolution_ceiling: float = _DEFAULT_DOPPLER_PAINT_RESOLUTION_CEILING,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Densifies a rest-frame spectrum for :func:`doppler_paint_lanczos`.

    It inserts PCHIP knots only where the local ``R`` falls below the value of
    :func:`template_min_resolution_for_doppler_paint` for ``wave_obs_um``, and keeps the
    native samples (see ``simulate_rate_map._upsample_spectrum``).

    Returns
    -------
    wave_rest_um, flux_rest
        Float64 arrays, with strictly ascending wavelength.
    """
    from astropy import units as u

    from hispecdrp.simulations.simulate_rate_map import _upsample_spectrum

    w_rest = np.asarray(wave_rest_um, dtype=np.float64).ravel()
    f_rest = np.asarray(flux_rest, dtype=np.float64).ravel()
    if w_rest.size != f_rest.size:
        raise ValueError("wave_rest_um and flux_rest must have the same length")
    r_req = template_min_resolution_for_doppler_paint(
        wave_obs_um,
        samples_per_pixel=samples_per_pixel,
        resolution_floor=resolution_floor,
        resolution_ceiling=resolution_ceiling,
    )
    wd, fd = _upsample_spectrum(
        w_rest * u.um,
        f_rest * u.dimensionless_unscaled,
        desired_sampling_resolution=float(r_req),
    )
    return (
        np.asarray(wd.value, dtype=np.float64).ravel(),
        np.asarray(fd.value, dtype=np.float64).ravel(),
    )


def doppler_paint_lanczos(
    wave_obs_um: np.ndarray,
    wave_rest_um: np.ndarray,
    flux_rest: np.ndarray,
    rv_m_s: float,
    *,
    zb: float = 0.0,
    order: int = 3,
    prepare_for_obs_grid: np.ndarray | None = None,
    prepare_samples_per_pixel: float = _DEFAULT_DOPPLER_PAINT_SAMPLES_PER_PIXEL,
) -> np.ndarray:
    """
    Resamples a rest-frame spectrum onto an observed wavelength grid with Lanczos interpolation.

    It uses the same kernel as the line-mask CCF (:func:`interpolate_lanczos`). At the
    injected radial velocity ``rv_m_s`` and barycentric factor ``zb``,

    .. math::

        F_{\\rm obs}(\\lambda) = F_{\\rm rest}\\!\\left(
            \\lambda\\,\\frac{1+z_b}{1+v/c}
        \\right)

    which is the inverse of the mask Doppler map
    :math:`\\lambda_{\\rm obs}=\\lambda_{\\rm rest}(1+v/c)/(1+z_b)`.

    Parameters
    ----------
    wave_obs_um
        The observed wavelengths (µm).
    wave_rest_um, flux_rest
        The rest-frame knots (µm) and fluxes; ``wave_rest_um`` must be strictly ascending.
    rv_m_s
        The injected stellar RV (m/s).
    zb
        The barycentric redshift factor, with the same convention as the mask CCF.
    order
        The Lanczos order *a* (default ``3``); ``1`` selects linear interpolation. It is
        clamped to ``[1, MAX_LANCZOS_ORDER]``.
    prepare_for_obs_grid
        When set to the target observed wavelength grid (µm), ``wave_rest_um`` and
        ``flux_rest`` are first densified with :func:`prepare_template_for_doppler_paint`
        so that the template has enough knots per BSPEC pixel for cm/s Doppler shifts.
        Leave it out for sub-pixel sampling of an already-discretized L2 spectrum.
    prepare_samples_per_pixel
        The samples per pixel passed to :func:`prepare_template_for_doppler_paint` when
        ``prepare_for_obs_grid`` is set (default ``8``).

    Returns
    -------
    np.ndarray
        The flux on ``wave_obs_um`` (float64).

    See Also
    --------
    :func:`prepare_template_for_doppler_paint`
        Instrument-linked template densification before paint.
    :func:`~hispecdrp.primitives.utils.cubic_spline.doppler_paint_cubic_spline`
        Alternate not-a-knot cubic paint (not the science/CCF-matching path).
    """
    w_obs = np.asarray(wave_obs_um, dtype=np.float64).ravel()
    w_rest = np.asarray(wave_rest_um, dtype=np.float64).ravel()
    f_rest = np.asarray(flux_rest, dtype=np.float64).ravel()
    if prepare_for_obs_grid is not None:
        w_rest, f_rest = prepare_template_for_doppler_paint(
            w_rest,
            f_rest,
            np.asarray(prepare_for_obs_grid, dtype=np.float64).ravel(),
            samples_per_pixel=float(prepare_samples_per_pixel),
        )
    if w_rest.size != f_rest.size:
        raise ValueError("wave_rest_um and flux_rest must have the same length")
    if w_rest.size < 1:
        raise ValueError("need at least one rest-frame knot")
    if w_rest.size >= 2 and not np.all(np.diff(w_rest) > 0.0):
        raise ValueError("wave_rest_um must be strictly ascending")

    pio = int(order)
    if pio < 1:
        pio = 1
    elif pio > MAX_LANCZOS_ORDER:
        pio = MAX_LANCZOS_ORDER

    beta = (1.0 + float(zb)) / doppler_shift_wave(1.0, float(rv_m_s))
    xq = w_obs * beta
    n = int(w_rest.size)
    out = np.empty(xq.size, dtype=np.float64)
    for i in range(xq.size):
        out[i] = interpolate_lanczos(float(xq[i]), w_rest, f_rest, n, pio)
    return out


# Backward-compatible alias (former Lagrange paint name).
doppler_paint_lagrange = doppler_paint_lanczos
