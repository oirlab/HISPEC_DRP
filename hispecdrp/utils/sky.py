"""
Sky background spectra: file paths, loading, and sampling onto a wavelength grid.

Sky files are downloaded from Google Drive into the resource cache by
`~hispecdrp.utils.resources.get_resource_path`.
"""

import os

import astropy.units as u
from astropy.units import Quantity
import numpy as np

from ..primitives.utils.spectral_utils import resample_spectrum
from .resources import get_resource_path


__all__ = [
    "get_sky_spectrum",
    "get_skybackground_path",
    "load_sky_spectrum",
]


def get_skybackground_path(path: str, base_dir: str | None = None) -> str:
    """
    Returns the full path of a sky background file.

    Parameters
    ----------
    path : str
        An absolute path, which is returned unchanged, or a filename relative to ``base_dir``.
    base_dir : str or None
        The directory that a relative ``path`` is joined to. If None, ``path`` is the name of a file
        in the resource cache, which is downloaded from Google Drive if it is not there yet.

    Returns
    -------
    str
        The path of the sky background file.
    """
    if os.path.isabs(path):
        return path
    if base_dir is None:
        return get_resource_path(path)
    return os.path.join(base_dir, path)


def load_sky_spectrum(filepath: str, wl_min_um: float = 0.8, wl_max_um: float = 3.0):
    """
    Loads a sky background file and returns its wavelength and flux density through one fiber.

    The file has two columns: wavelength in nm and surface brightness in ph/s/m²/arcsec²/nm.
    The surface brightness is multiplied by the solid angle of the HK fiber core on the sky and
    converted to a flux density.

    Parameters
    ----------
    filepath : str
        The path of the sky background file.
    wl_min_um, wl_max_um : float
        The wavelength range to keep, in microns.

    Returns
    -------
    wavelength : Quantity
        The wavelength in microns.
    flux : Quantity
        The flux density in erg/s/cm²/Å.
    """
    sky_wl, sky_flux_ph = np.loadtxt(filepath).T
    sky_wl *= u.nm
    sky_flux_ph *= u.ph / u.s / u.m**2 / u.arcsecond**2 / u.nm

    # calculation assuming fiber is size of diffraction limit
    # diffraction_limit = (sky_wl/tele_diameter.to(u.micron)*u.radian).to(u.arcsec)
    # solidangle = diffraction_limit**2 * 1.13

    # calculation based on HK fiber core size, telescope focal length
    fiber_core = 5.5 * u.um
    focal_length = 17.5 * u.m
    solidangle = ((fiber_core / focal_length).to(u.dimensionless_unscaled) * u.radian) ** 2

    sky_flux_ph = (sky_flux_ph * solidangle).to(
        u.photon / (u.s * u.nm * u.m**2),
    )

    sky_flux = sky_flux_ph.to(
        u.erg / (u.s * u.cm**2 * u.AA),
        equivalencies=u.spectral_density(sky_wl),
    )

    mask = (
        np.isfinite(sky_wl.value)
        & (sky_wl >= wl_min_um * u.micron)
        & (sky_wl <= wl_max_um * u.micron)
    )
    sky_wl = sky_wl[mask]
    sky_flux = sky_flux[mask]

    return sky_wl.to(u.micron), sky_flux.to(u.erg / (u.s * u.cm**2 * u.AA))


def get_sky_spectrum(
    wavelength: Quantity | None = None,
    resolution: float | None = None,
    sky_filename: str = "mk_skybg_zm_1.0_1.0_ph.dat",
) -> tuple[Quantity, Quantity]:
    """
    Loads the sky background spectrum and samples it on a wavelength grid.

    Parameters
    ----------
    wavelength : Quantity or None
        The wavelength grid to interpolate the sky onto. If None, the sky is returned on the sky
        file's own grid, or on the grid set by ``resolution``.
    resolution : float or None
        The resolving power that the returned grid Nyquist samples, used only when ``wavelength``
        is None. The sky is resampled with a cubic spline onto a log-spaced grid with two samples
        per resolution element, and the values below zero that the spline makes next to the
        emission lines are set to zero. If None, the sky is not resampled.
    sky_filename : str
        The name of the sky background file in the resource cache.

    Returns
    -------
    wavelength, flux : Quantity
        The wavelength grid and the sky flux on it, in the sky file's flux unit.
    """
    if sky_filename is None:
        raise ValueError("Sky background filename must be provided.")

    sky_wl, sky_flux = load_sky_spectrum(get_skybackground_path(sky_filename))

    if wavelength is not None:
        sky_flux_interp = (
            np.interp(wavelength.value, sky_wl.to_value(wavelength.unit), sky_flux.value)
            * sky_flux.unit
        )
        return wavelength, sky_flux_interp

    if resolution is None:
        return sky_wl, sky_flux

    sky_wl_um = sky_wl.to_value(u.micron)
    new_wl_um, new_flux = resample_spectrum(
        sky_wl_um,
        sky_flux.value,
        output_sampling_resolution=resolution,
    )
    new_flux = np.maximum(new_flux, 0.0)
    return new_wl_um * u.micron, new_flux * sky_flux.unit
