"""
Prints the spectral resolutions of the Zemax effective LSF of each fiber and order of BSPEC and RSPEC
(the orders of ``HISPECConfig.get_order_list``),
as the ``SPECTRAL_RESOLUTIONS`` dict of ``hispecdrp/resources/spectral_resolutions.py``.

At each detector column of an order, the LSF is interpolated between the two Zemax effective LSFs
that bracket the column's wavelength, as the simulations do (``_make_zemax_epsf_lsfs`` and
``_get_epsf_segments`` in ``simulations/lsf.py``). Its FWHM in pixels is measured where it falls to
half its peak on each side, interpolated linearly between the LSF samples, and turned into a
wavelength with the local dispersion of the Zemax wavelength solution. The resolution at the column
is the wavelength over that FWHM. Each order gets the min, max and median resolution over its
columns, and its wavelength range.

Run it with ``python -m hispecdrp.scripts.make_spectral_resolutions``.
"""

import numpy as np

from hispecdrp.datamodels.hispec_config import HISPECConfig
from hispecdrp.simulations.lsf import _get_epsf_segments, _make_zemax_epsf_lsfs
from hispecdrp.simulations.simulate_rate_map import _get_order_wavelengths, get_zemax_hdf_data


def get_fwhm_pixels(lsfs: np.ndarray, oversample: int) -> np.ndarray:
    """
    Returns the FWHM in detector pixels of each LSF, measured where it falls to half its peak on each side.

    Parameters
    ----------
    lsfs : np.ndarray
        The LSFs, with shape (Nlsf, Nsample), sampled oversample times per pixel.
    oversample : int
        The number of LSF samples per detector pixel.

    Returns
    -------
    np.ndarray
        The FWHM of each LSF in pixels, with shape (Nlsf,).
    """
    fwhm = np.empty(len(lsfs))
    for i, lsf in enumerate(lsfs):
        peak = np.argmax(lsf)
        half = lsf[peak] / 2
        left = np.flatnonzero(lsf[:peak] < half)[-1]
        right = peak + np.flatnonzero(lsf[peak:] < half)[0]
        # Linear interpolation of the half-maximum crossing between the two samples around it
        x_left = left + (half - lsf[left]) / (lsf[left + 1] - lsf[left])
        x_right = right - 1 + (half - lsf[right - 1]) / (lsf[right] - lsf[right - 1])
        fwhm[i] = (x_right - x_left) / oversample
    return fwhm


def main():
    resolutions = {}
    for spectrograph in ("BSPEC", "RSPEC"):
        zemax_data = get_zemax_hdf_data(spectrograph)
        pixels = np.arange(zemax_data["Ncols"])
        for fiber in (1, 2, 3):
            resolutions.setdefault(fiber, {})
            for order in sorted(HISPECConfig.get_order_list(spectrograph)):
                psf_wavelengths, lsfs, oversample = _make_zemax_epsf_lsfs(zemax_data, fiber, order)
                wave = _get_order_wavelengths(zemax_data, spectrograph, fiber, order, pixels)
                segment, t = _get_epsf_segments(psf_wavelengths, wave)
                column_lsfs = (1.0 - t)[:, None] * lsfs[segment] + t[:, None] * lsfs[segment + 1]
                fwhm_wave = get_fwhm_pixels(column_lsfs, oversample) * np.abs(np.gradient(wave))
                resolution = wave / fwhm_wave
                resolutions[fiber][order] = {
                    "min": float(np.min(resolution)),
                    "max": float(np.max(resolution)),
                    "median": float(np.median(resolution)),
                    "wave_min": float(np.min(wave)),
                    "wave_max": float(np.max(wave)),
                }

    print("SPECTRAL_RESOLUTIONS = {")
    for fiber, orders in resolutions.items():
        print(f"    {fiber}: {{")
        for order, values in orders.items():
            entries = ", ".join(f'"{key}": {value:.8g}' for key, value in values.items())
            print(f"        {order}: {{{entries}}},")
        print("    },")
    print("}")


if __name__ == "__main__":
    main()
