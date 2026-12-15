"""
Lanczos interpolation of sampled spectra.

The interpolation runs in pixel-index space on a sorted wavelength grid, so it handles mildly
irregular spacing. An order of ``1`` is linear interpolation, and an order ``a >= 2`` uses the
Lanczos-*a* windowed sinc, renormalized near the edges of the grid. The line-mask CCF in
:mod:`~hispecdrp.primitives.utils.ccf.ccf_utils` uses this kernel.
"""
from __future__ import annotations

import math

import numpy as np

from ...utils.parallelization_utils import njit

__all__ = [
    "MAX_LANCZOS_ORDER",
    "evaluate_lanczos_kernel",
    "get_fractional_pixel_index",
    "get_lanczos_weights",
    "interpolate_lanczos",
    "interpolate_lanczos_with_variance",
]

# The largest Lanczos order *a*; the stencil spans up to ``2*a`` pixels.
MAX_LANCZOS_ORDER = 8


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
