"""
Lanczos interpolation of sampled spectra.

The interpolation runs in pixel-index space on a sorted wavelength grid, so it handles mildly
irregular spacing. An order of ``1`` is linear interpolation, and an order ``a >= 2`` uses the
Lanczos-*a* windowed sinc, renormalized near the edges of the grid.
:func:`get_lanczos_integral_weights` gives the mean of the interpolant over an interval from the
exact integral of the kernel. The line-mask CCF in
:mod:`~hispecdrp.primitives.utils.ccf.ccf_utils` uses this kernel.
"""

import math

import numpy as np

from ...utils.parallelization_utils import njit
from .linear_interp import get_linear_integral_weights


__all__ = [
    "evaluate_lanczos_kernel",
    "get_fractional_pixel_index",
    "get_lanczos_integral_weights",
    "get_lanczos_weights",
    "interpolate_lanczos",
    "interpolate_lanczos_with_variance",
]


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
    renormalizing the truncated kernel near the edges. An ``xq`` outside ``[x[0], x[n-1]]``
    returns the end sample.
    """
    if n <= 0:
        return np.nan
    if n == 1:
        return float(y[0])

    o = order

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

    o = order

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
        if (not np.isfinite(es0) or es0 <= 0.0) or (not np.isfinite(es1) or es1 <= 0.0):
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

    o = order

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


@njit(cache=True, nogil=True)
def _sine_integral(x: float) -> float:
    """
    Returns the sine integral Si(x), the integral of sin(t)/t from 0 to x, to machine precision.

    It sums the power series for ``|x| <= 2`` and evaluates the continued fraction of the
    exponential integral E1(i|x|) by the modified Lentz method above that (Press et al.,
    *Numerical Recipes*, 3rd ed., §6.8.2).
    """
    t = abs(x)
    if t == 0.0:
        return 0.0
    if t <= 2.0:
        # Si(t) = sum over k of (-1)^k t^(2k+1) / ((2k+1) (2k+1)!)
        term = t
        si = t
        k = 0
        while True:
            k += 1
            term *= -t * t / ((2 * k) * (2 * k + 1))
            add = term / (2 * k + 1)
            si += add
            if abs(add) < 1e-17 * abs(si):
                break
    else:
        # E1(it) as a continued fraction; then Si(t) = π/2 + Im(e^{-it} × the fraction)
        b = complex(1.0, t)
        c = 1.0 / 1e-300
        d = 1.0 / b
        h = d
        i = 1
        while True:
            i += 1
            a = -float((i - 1) * (i - 1))
            b += 2.0
            d = 1.0 / (a * d + b)
            c = b + a / c
            step = c * d
            h *= step
            if abs(step.real - 1.0) + abs(step.imag) < 1e-16:
                break
        h = complex(math.cos(t), -math.sin(t)) * h
        si = 0.5 * math.pi + h.imag
    return si if x > 0.0 else -si


@njit(cache=True, nogil=True)
def _integrate_lanczos_kernel(x: float, a: float) -> float:
    """
    Returns the exact integral of the Lanczos-*a* kernel ``sinc(s) sinc(s/a)`` from 0 to ``x``.

    The kernel is 0 for ``|s| >= a``, so the integral stays at its value at ``±a`` beyond that.
    With ``u = πx``, ``k1 = 1 - 1/a`` and ``k2 = 1 + 1/a``, the integral is
    ``a / (2π) × (-2 sin(u) sin(u/a) / u + k2 Si(k2 u) - k1 Si(k1 u))``.
    """
    if x > a:
        x = a
    if x < -a:
        x = -a
    if x == 0.0:
        return 0.0
    u = math.pi * x
    k1 = 1.0 - 1.0 / a
    k2 = 1.0 + 1.0 / a
    return (
        a
        / (2.0 * math.pi)
        * (
            -2.0 * math.sin(u) * math.sin(u / a) / u
            + k2 * _sine_integral(k2 * u)
            - k1 * _sine_integral(k1 * u)
        )
    )


@njit(cache=True, nogil=True)
def get_lanczos_integral_weights(
    lo: float,
    hi: float,
    x: np.ndarray,
    n: int,
    order: int,
    out_w: np.ndarray,
) -> tuple[int, int]:
    """
    Writes into ``out_w`` the weights of the samples whose weighted sum is the mean of their interpolant from ``lo`` to ``hi``.

    The samples are at the ascending abscissae ``x[:n]``, and ``lo < hi`` must lie within
    ``[x[0], x[n-1]]``. An ``order`` of 1 gives the exact mean of the linear interpolant
    (:func:`~hispecdrp.primitives.utils.linear_interp.get_linear_integral_weights`).

    An ``order`` of 2 or more uses the Lanczos-*a* kernel with ``a = order``, in the same
    pixel-index space as :func:`interpolate_lanczos`. The weight of each sample is the exact
    integral of its kernel over ``[lo, hi]``, from :func:`_integrate_lanczos_kernel`, summed over
    the pixel intervals in which the pixel index is linear in ``x``. The weights are then divided
    by their sum, as :func:`interpolate_lanczos` divides its kernel values by theirs, so a
    constant spectrum keeps its value. As ``hi - lo`` goes to 0, the weights become those of
    :func:`interpolate_lanczos` at that point.

    The weights go in ``out_w[0:k]`` for the samples ``s … s+k-1``, and the function returns
    ``(s, k)``. It returns ``(-1, 0)`` when ``out_w`` is too short or the weights sum to 0.
    """
    if order == 1:
        return get_linear_integral_weights(lo, hi, x, n, out_w)
    a = float(order)
    j_lo = min(max(int(np.searchsorted(x[:n], lo, side="right")) - 1, 0), n - 2)
    j_hi = min(max(int(np.searchsorted(x[:n], hi, side="left")) - 1, 0), n - 2)
    i0 = max(j_lo - order + 1, 0)
    i1 = min(j_hi + order, n - 1)
    k = i1 - i0 + 1
    if k > out_w.shape[0]:
        return -1, 0
    out_w[:k] = 0.0
    for j in range(j_lo, j_hi + 1):
        x0 = x[j]
        dx = x[j + 1] - x0
        lam_a = max(lo, x0)
        lam_b = min(hi, x[j + 1])
        if lam_b <= lam_a or dx == 0.0:
            continue
        # Within this interval the pixel index is j + (λ - x[j]) / dx, so dλ = dx dp
        p_a = j + (lam_a - x0) / dx
        p_b = j + (lam_b - x0) / dx
        for m in range(k):
            i = i0 + m
            out_w[m] += dx * (
                _integrate_lanczos_kernel(p_b - i, a) - _integrate_lanczos_kernel(p_a - i, a)
            )
    total = 0.0
    for m in range(k):
        total += out_w[m]
    if total == 0.0:
        return -1, 0
    for m in range(k):
        out_w[m] /= total
    return i0, k
