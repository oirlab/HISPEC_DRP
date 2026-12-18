"""LSF helpers for the simulations.

:func:`sigma_pix_from_gaussian_lsf_model` converts the widths of an empirical LFC LSF
(:class:`~hispecdrp.datamodels.gausslsf.GaussianLSFModel`) to Gaussian σ in pixels.

:func:`make_zemax_epsf_lsfs`, :func:`make_epsf_fine_grid` and :func:`convolve_epsf_lsf` give the
1D effective LSF of the Zemax model (``lsf="zemax_epsf"`` in
:func:`~hispecdrp.simulations.simulate_level1.simulate_L1`): the Zemax effective PSFs of
``simulate_rate_map`` summed over all their rows, applied in detector pixels.
"""

from numba import njit
import numpy as np

from ..primitives.utils.cubic_spline import cubic_spline_build, cubic_spline_eval
from .simulate_rate_map import _BAD_ZEMAX_PSFS, _crop_psfs_to_odd, create_zemax_epsfs


_SIGMA_TO_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))


def _fwhm_wave_from_lsf_params(lsf_params) -> np.ndarray:
    """Per-pixel FWHM in wavelength; accept 2-D FWHM or 3-D ``(..., 3)`` layout."""
    arr = np.asarray(lsf_params, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return arr[..., 1] * _SIGMA_TO_FWHM
    return arr


def sigma_pix_from_gaussian_lsf_model(
    lsf_model,
    wave_2d: np.ndarray,
    fiber: int,
) -> np.ndarray:
    """Map :class:`~hispecdrp.datamodels.gausslsf.GaussianLSFModel` FWHM→σ in pixels."""
    fiber = int(fiber)
    wave_2d = np.asarray(wave_2d, dtype=np.float64)
    fwhm_wave = _fwhm_wave_from_lsf_params(
        getattr(lsf_model, f"lsf_params_fib{fiber}"),
    )
    if fwhm_wave.shape != wave_2d.shape:
        raise ValueError(
            f"lsf_params_fib{fiber} shape {fwhm_wave.shape} does not match "
            f"wave_2d shape {wave_2d.shape}",
        )
    # Floor dispersion with a fraction of the per-order median |dλ/dpix| so
    # flat / NaN WAVE edge pixels do not explode σ into terabyte kernels.
    sigma_pix = np.empty_like(wave_2d)
    for i in range(wave_2d.shape[0]):
        dw = np.abs(np.gradient(wave_2d[i]))
        med_dw = float(np.nanmedian(dw[np.isfinite(dw) & (dw > 0.0)]))
        if not np.isfinite(med_dw) or med_dw <= 0.0:
            med_dw = 1.0e-6
        dw = np.where(np.isfinite(dw) & (dw > 0.05 * med_dw), dw, med_dw)
        sigma_pix[i] = (fwhm_wave[i] / _SIGMA_TO_FWHM) / dw
        bad = ~np.isfinite(sigma_pix[i]) | (sigma_pix[i] <= 0.0)
        if np.any(bad):
            fill = float(np.nanmedian(sigma_pix[i][~bad])) if np.any(~bad) else 1.0
            sigma_pix[i] = np.where(bad, fill, sigma_pix[i])
        # Detector-pixel LSF widths are O(1); clamp pathological outliers.
        sigma_pix[i] = np.clip(sigma_pix[i], 0.25, 20.0)
    return sigma_pix


def make_zemax_epsf_lsfs(
    zemax_data: dict,
    fiber: int,
    order: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Returns the 1D effective LSFs of one fiber and order: the Zemax effective PSFs summed over all
    their rows, one for each Zemax PSF wavelength.

    The effective PSFs are made as in ``psf_prf_convolution_rate_map``: the PSF stamps in
    ``_BAD_ZEMAX_PSFS`` are left out, the rest are cropped to an odd size and summed over a
    detector pixel by ``create_zemax_epsfs``. Each LSF value is the fraction of a monochromatic
    line's light that falls in a pixel centred that far from the line, along the detector columns.

    Parameters
    ----------
    zemax_data : dict
        The Zemax model data from ``get_zemax_hdf_data``.
    fiber : int
        The fiber.
    order : int
        The echelle order.

    Returns
    -------
    psf_wavelengths : ndarray
        The wavelength of each LSF in microns, increasing, with shape (Npsf,).
    lsfs : ndarray
        The LSFs, with shape (Npsf, Nlsf). Sample m is at an offset of (m - Nlsf // 2) / oversample
        detector pixels from the line, and the samples one pixel apart sum to 1 at every offset.
    oversample : int
        The number of LSF samples per detector pixel.
    """
    order_data = zemax_data[fiber][order]
    oversample = zemax_data["pixel_size"] / order_data["psf_data_spacing"]
    if not float(oversample).is_integer():
        raise ValueError("Oversample factor must be an integer")
    oversample = int(oversample)
    psf_wavelengths = np.asarray(order_data["psf_wavelengths"], dtype=np.float64)
    keep = np.delete(np.argsort(psf_wavelengths), _BAD_ZEMAX_PSFS.get(fiber, {}).get(order, []))
    psfs = _crop_psfs_to_odd(np.asarray(order_data["psf_stamps"], dtype=np.float64)[keep])
    lsfs = create_zemax_epsfs(psfs, oversample).sum(axis=1)
    # Each effective PSF sample is the PSF summed over a pixel, so the sum over all rows counts
    # every PSF sample oversample times, and the LSF samples one pixel apart sum to oversample
    # times the PSF's total.
    lsfs = lsfs / (oversample * psfs.sum(axis=(1, 2)))[:, None]
    return psf_wavelengths[keep], lsfs, oversample


def make_epsf_fine_grid(
    wave_pix: np.ndarray,
    oversample: int,
    Nlsf: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns a grid of oversample samples per detector pixel over one order, aligned with the
    pixel centres, and its wavelengths.

    The grid reaches past each end of the order by the LSF's half-width plus one pixel, so the end
    pixels get the light from beyond the order. The wavelengths are a cubic spline of the wavelength
    solution vs. pixel, extrapolated with the end cubics beyond the order.

    Parameters
    ----------
    wave_pix : ndarray
        The wavelength of each pixel of the order in microns, with shape (Npix,).
    oversample : int
        The number of grid samples per pixel.
    Nlsf : int
        The number of LSF samples, from ``make_zemax_epsf_lsfs``.

    Returns
    -------
    x_fine : ndarray
        The grid in pixels, where pixel p is centred at p.
    wave_fine : ndarray
        The wavelength of each grid sample in microns.
    """
    Npad = (Nlsf // 2) // oversample + 1
    x_fine = np.arange(-Npad * oversample, (wave_pix.size - 1 + Npad) * oversample + 1) / oversample
    wave_fine = cubic_spline_eval(
        cubic_spline_build(np.arange(wave_pix.size, dtype=np.float64), wave_pix),
        x_fine,
    )
    return x_fine, wave_fine


def convolve_epsf_lsf(
    x_fine: np.ndarray,
    wave_fine: np.ndarray,
    density: np.ndarray,
    psf_wavelengths: np.ndarray,
    lsfs: np.ndarray,
    oversample: int,
    Npix: int,
) -> np.ndarray:
    """
    Returns the photon rate in each pixel of one order for a photon rate density on the grid of
    ``make_epsf_fine_grid``, spread over the pixels with the effective LSFs.

    Each grid sample holds the density times its width in wavelength, which is ``|dλ/dx|`` over
    oversample. Its LSF is linearly interpolated in wavelength between the two LSFs that bracket
    its wavelength, and extrapolated from the end pair beyond them, as the rate map does with the
    effective PSFs. The grid is aligned with the pixel centres, so every pixel falls on an LSF
    sample and the LSF is not interpolated in position.

    Parameters
    ----------
    x_fine : ndarray
        The grid in pixels from ``make_epsf_fine_grid``.
    wave_fine : ndarray
        The wavelength of each grid sample in microns.
    density : ndarray
        The photon rate density at each grid sample, in ph/s/µm.
    psf_wavelengths : ndarray
        The wavelength of each LSF in microns, from ``make_zemax_epsf_lsfs``.
    lsfs : ndarray
        The LSFs, with shape (Npsf, Nlsf), from ``make_zemax_epsf_lsfs``.
    oversample : int
        The number of LSF and grid samples per pixel.
    Npix : int
        The number of pixels in the order.

    Returns
    -------
    ndarray
        The photon rate in each pixel in ph/s, with shape (Npix,).
    """
    photons = density * np.abs(np.gradient(wave_fine, x_fine)) / oversample
    segment = np.clip(np.searchsorted(psf_wavelengths, wave_fine) - 1, 0, psf_wavelengths.size - 2)
    t = (wave_fine - psf_wavelengths[segment]) / (
        psf_wavelengths[segment + 1] - psf_wavelengths[segment]
    )
    x_fine_index = np.round(x_fine * oversample).astype(np.int64)
    rate = np.zeros(Npix)
    _deposit_epsf_lsf_numba(rate, x_fine_index, photons, segment, t, lsfs, oversample)
    return rate


@njit(cache=True)
def _deposit_epsf_lsf_numba(
    rate: np.ndarray,
    x_fine_index: np.ndarray,
    photons: np.ndarray,
    segment: np.ndarray,
    t: np.ndarray,
    lsfs: np.ndarray,
    oversample: int,
) -> None:
    """
    Adds each grid sample's photons to the pixels with its interpolated LSF.

    Grid sample k sits at x_fine_index[k] / oversample pixels. Pixel p gets LSF sample m when
    p * oversample = x_fine_index[k] + m - Nlsf // 2.
    """
    Npix = rate.shape[0]
    Nlsf = lsfs.shape[1]
    for k in range(photons.shape[0]):
        if photons[k] == 0.0:
            continue
        j = segment[k]
        offset = x_fine_index[k] - Nlsf // 2
        for m in range(Nlsf):
            if (offset + m) % oversample != 0:
                continue
            p = (offset + m) // oversample
            if p < 0 or p >= Npix:
                continue
            rate[p] += photons[k] * ((1.0 - t[k]) * lsfs[j, m] + t[k] * lsfs[j + 1, m])
