"""LSF helpers for the simulations.

:func:`make_zemax_elsf` gives the Zemax effective LSF at each wavelength of a wavelength grid: the
Zemax effective PSFs of ``simulate_rate_map`` summed over their rows, interpolated in wavelength,
and sampled at the grid's local step.

The private helpers ``_make_zemax_epsf_lsfs``, ``_make_epsf_fine_grid`` and ``_convolve_epsf_lsf``
apply the same effective LSF in detector pixels (``lsf="zemax"`` in
:func:`~hispecdrp.simulations.simulate_level1.simulate_L1`), and
``_sigma_pix_from_gaussian_lsf_model`` converts the widths of an empirical LFC LSF
(:class:`~hispecdrp.datamodels.gausslsf.GaussianLSFModel`) to Gaussian σ in pixels.
"""

from numba import njit
import numpy as np

from ..primitives.utils.cubic_spline import cubic_spline_build, cubic_spline_eval
from .simulate_rate_map import (
    _BAD_ZEMAX_PSFS,
    _crop_psfs_to_odd,
    _get_order_wavelengths,
    create_zemax_epsfs,
    get_zemax_hdf_data,
)


_SIGMA_TO_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))


def _fwhm_wave_from_lsf_params(lsf_params) -> np.ndarray:
    """Per-pixel FWHM in wavelength; accept 2-D FWHM or 3-D ``(..., 3)`` layout."""
    arr = np.asarray(lsf_params, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return arr[..., 1] * _SIGMA_TO_FWHM
    return arr


def _sigma_pix_from_gaussian_lsf_model(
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


def _make_zemax_epsf_lsfs(
    zemax_data: dict,
    fiber: int,
    order: int,
    bad_psf_indices: dict[int, dict[int, list[int]]] = _BAD_ZEMAX_PSFS,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Returns the 1D effective LSFs of one fiber and order: the Zemax effective PSFs summed over all
    their rows, one for each Zemax PSF wavelength.

    The effective PSFs are made as in ``psf_prf_convolution_rate_map``: the PSF stamps in
    ``bad_psf_indices`` are left out, the rest are cropped to an odd size and summed over a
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
    bad_psf_indices : dict
        The Zemax PSF stamps to leave out, as {fiber: {order: [indices]}}, where the indices count
        the order's PSFs sorted by wavelength. Default is ``_BAD_ZEMAX_PSFS``. With {}, every PSF is
        used.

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
    keep = np.delete(np.argsort(psf_wavelengths), bad_psf_indices.get(fiber, {}).get(order, []))
    psfs = _crop_psfs_to_odd(np.asarray(order_data["psf_stamps"], dtype=np.float64)[keep])
    lsfs = create_zemax_epsfs(psfs, oversample).sum(axis=1)
    # Each effective PSF sample is the PSF summed over a pixel, so the sum over all rows counts
    # every PSF sample oversample times, and the LSF samples one pixel apart sum to oversample
    # times the PSF's total.
    lsfs = lsfs / (oversample * psfs.sum(axis=(1, 2)))[:, None]
    return psf_wavelengths[keep], lsfs, oversample


def _get_epsf_segments(
    psf_wavelengths: np.ndarray,
    wave: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns, for each wavelength, the index of the first of the two LSFs that bracket it and its
    linear interpolation weight, as the rate map does with the effective PSFs.

    Beyond the first and last PSF wavelengths, the end pair is used and the weight extrapolates.

    Parameters
    ----------
    psf_wavelengths : ndarray
        The wavelength of each LSF in microns, increasing, with shape (Npsf,).
    wave : ndarray
        The wavelengths in microns.

    Returns
    -------
    segment : ndarray
        The index of the first LSF of the pair at each wavelength.
    t : ndarray
        The weight of the second LSF of the pair at each wavelength.
    """
    segment = np.clip(np.searchsorted(psf_wavelengths, wave) - 1, 0, psf_wavelengths.size - 2)
    t = (wave - psf_wavelengths[segment]) / (
        psf_wavelengths[segment + 1] - psf_wavelengths[segment]
    )
    return segment, t


def make_zemax_elsf(
    fiber: int,
    order: int,
    wave: np.ndarray | None = None,
    spectrograph: str = "BSPEC",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns the Zemax effective LSF of one fiber and order at each wavelength of a wavelength grid,
    sampled in wavelength at the grid's local step.

    The grid is the given wavelengths, or the Zemax wavelength solution at each detector column of
    the order if none are given. The LSF at each wavelength is linearly interpolated between the two
    LSFs of ``_make_zemax_epsf_lsfs`` that bracket it, and extrapolated from the end pair beyond
    them, and padded with one sample of zeros. Its pixel offsets are turned into wavelength
    offsets with the local dispersion of the Zemax wavelength solution (``_get_order_wavelengths``),
    keeping its sign, and it is linearly interpolated onto offsets that are multiples of the grid's
    local step (``np.gradient(wave)``). On the Zemax wavelength solution these are whole-pixel
    offsets. The kernel is wide enough to hold the whole LSF at every wavelength, and each kernel is
    normalized to sum to 1, so it can be convolved with a spectrum sampled on the grid.

    Parameters
    ----------
    fiber : int
        The fiber.
    order : int
        The echelle order. It must contain the wavelengths.
    wave : ndarray or None, optional
        The wavelengths in microns, with shape (Nwave,). Default is None, which uses the Zemax
        wavelength solution of the order at each detector column.
    spectrograph : str, optional
        'BSPEC' or 'RSPEC'. Default is 'BSPEC'.

    Returns
    -------
    wave : ndarray
        The wavelength of each LSF in microns, with shape (Nwave,).
    elsfs : ndarray
        The effective LSF at each wavelength, with shape (Nwave, Nkernel). Each row sums to 1.
        Row i is the LSF of a line at wave[i], centred on its middle sample, with its samples one
        grid step apart, where the step at wave[i] is np.gradient(wave)[i].
    """
    zemax_data = get_zemax_hdf_data(spectrograph)
    psf_wavelengths, lsfs, oversample = _make_zemax_epsf_lsfs(zemax_data, fiber, order)
    Nlsf = lsfs.shape[1] + 2
    pixel_offsets = (np.arange(Nlsf) - Nlsf // 2) / oversample

    # Zemax wavelength solution, in the HDF's x direction like the PSFs.
    pixels = np.arange(zemax_data["Ncols"])
    wave_pix = _get_order_wavelengths(zemax_data, spectrograph, fiber, order, pixels)
    if wave is None:
        wave = wave_pix

    # Local dispersion (µm per pixel) at each wavelength.
    dwave_dpix = np.gradient(wave_pix)
    increasing = np.argsort(wave_pix)
    dwave_dpix = np.interp(wave, wave_pix[increasing], dwave_dpix[increasing])

    # LSF at each wavelength, interpolated between the bracketing LSFs and padded with one zero on
    # each side.
    segment, t = _get_epsf_segments(psf_wavelengths, wave)
    lsf_wave = np.zeros((wave.size, Nlsf))
    lsf_wave[:, 1:-1] = (1.0 - t)[:, None] * lsfs[segment] + t[:, None] * lsfs[segment + 1]

    # Kernel samples at multiples of the grid's local step, reaching the LSF's last sample at every
    # wavelength.
    step = np.gradient(wave)
    half_width = int(np.ceil(np.max(np.abs(dwave_dpix / step)) * pixel_offsets[-1]))
    kernel_steps = np.arange(-half_width, half_width + 1)

    elsfs = np.empty((wave.size, kernel_steps.size))
    for i in range(wave.size):
        x = kernel_steps * step[i] / dwave_dpix[i]
        elsfs[i] = np.interp(x, pixel_offsets, lsf_wave[i], left=0.0, right=0.0)
    elsfs /= elsfs.sum(axis=1, keepdims=True)
    return wave, elsfs


def _make_epsf_fine_grid(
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
        The number of LSF samples, from ``_make_zemax_epsf_lsfs``.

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


def _convolve_epsf_lsf(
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
    ``_make_epsf_fine_grid``, spread over the pixels with the Zemax effective LSFs.

    Each grid sample holds the density times its width in wavelength, which is ``|dλ/dx|`` over
    oversample. Its LSF is linearly interpolated in wavelength between the two LSFs that bracket
    its wavelength, and extrapolated from the end pair beyond them, as the rate map does with the
    effective PSFs. The grid is aligned with the pixel centres, so every pixel falls on an LSF
    sample and the LSF is not interpolated in position.

    Parameters
    ----------
    x_fine : ndarray
        The grid in pixels from ``_make_epsf_fine_grid``.
    wave_fine : ndarray
        The wavelength of each grid sample in microns.
    density : ndarray
        The photon rate density at each grid sample, in ph/s/µm.
    psf_wavelengths : ndarray
        The wavelength of each LSF in microns, from ``_make_zemax_epsf_lsfs``.
    lsfs : ndarray
        The LSFs, with shape (Npsf, Nlsf), from ``_make_zemax_epsf_lsfs``.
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
    segment, t = _get_epsf_segments(psf_wavelengths, wave_fine)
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
        for m in range((-offset) % oversample, Nlsf, oversample):
            p = (offset + m) // oversample
            if p < 0 or p >= Npix:
                continue
            rate[p] += photons[k] * ((1.0 - t[k]) * lsfs[j, m] + t[k] * lsfs[j + 1, m])
