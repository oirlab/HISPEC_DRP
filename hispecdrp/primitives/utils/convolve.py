"""Convolution of 1-D spectra with kernels that change along the spectrum."""

from __future__ import annotations

import numpy as np
from numba import njit

__all__ = ['convolve_numba_1d_chromatic', 'make_fine_uniform_grid']


def make_fine_uniform_grid(wave_pix: np.ndarray, samples_per_pixel: int = 8, pad_pixels: int = 20) -> np.ndarray:
    """
    Returns a uniform wavelength grid for the LSF convolution of one order.

    The grid covers the order's pixel wavelengths plus ``pad_pixels`` of the order's largest pixel
    width at each end, and its step is the order's smallest pixel width divided by
    ``samples_per_pixel``.

    Parameters
    ----------
    wave_pix : np.ndarray
        The wavelengths of the order's pixels.
    samples_per_pixel : int, optional
        The number of grid samples per pixel at the order's smallest pixel width. Default is 8.
    pad_pixels : int, optional
        The padding at each end of the order, in pixels of the order's largest pixel width.
        Default is 20.

    Returns
    -------
    np.ndarray
        The uniform grid, in the units of ``wave_pix``.
    """
    dispersion = np.abs(np.gradient(wave_pix))
    step = float(np.min(dispersion)) / samples_per_pixel
    pad = pad_pixels * float(np.max(dispersion))
    lo, hi = float(np.min(wave_pix)) - pad, float(np.max(wave_pix)) + pad
    return lo + step * np.arange(int(np.ceil((hi - lo) / step)) + 1)


@njit(nogil=True)
def _convolve_numba_1d_chromatic(
    spec_padded: np.ndarray,
    kernels: np.ndarray,
    spec_out: np.ndarray,
) -> np.ndarray:
    kernel_size = kernels.shape[1]
    for i in range(len(spec_out)):
        s = 0.0
        for j in range(kernel_size):
            s += spec_padded[i + j] * kernels[i, j]
        spec_out[i] = s
    return spec_out


def convolve_numba_1d_chromatic(
    spec: np.ndarray,
    kernels: np.ndarray,
    spec_out: np.ndarray | None = None,
) -> np.ndarray:
    """
    Convolve a 1-D spectrum with a wavelength-dependent LSF.

    ``kernels`` is ``(n_wave, n_kernel)`` with an odd ``n_kernel``. Each row is
    the normalized kernel at that sample. The wavelength grid must be uniform
    (same assumption as :meth:`~hispecdrp.datamodels.gausslsf.GaussianLSFModel.make_kernels`).
    """
    spec = np.asarray(spec)
    kernels = np.asarray(kernels)
    kernel_size = int(kernels.shape[1])
    if kernel_size % 2 == 0:
        raise ValueError(f"Kernel size must be odd; got {kernel_size}")
    if kernels.shape[0] != spec.shape[0]:
        raise ValueError(
            f"Kernels shape {kernels.shape} does not match spectrum length {spec.shape[0]}"
        )
    n_pad = kernel_size // 2
    spec_padded = np.pad(spec, n_pad, mode="edge")
    if spec_out is None:
        spec_out = np.full_like(spec, np.nan)
    elif spec_out.shape != spec.shape:
        raise ValueError(
            f"Output array shape {spec_out.shape} does not match spectrum shape {spec.shape}"
        )
    return _convolve_numba_1d_chromatic(spec_padded, kernels, spec_out)
