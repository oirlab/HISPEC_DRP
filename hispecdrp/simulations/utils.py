"""Generic utilities for the HISPEC simulations."""

import os

import astropy.units as u
import numpy as np
import scipy.constants
from astropy.units import Quantity

from ..datamodels import hispec_config
from ..primitives.utils.phoenix import get_phoenix_spectrum
from ..utils.spectral_template_utils import get_spectral_template_path, load_btsettl_spectrum

# Template flux density unit (what load_btsettl_spectrum returns).
_FLUX_UNIT = u.erg / u.s / u.cm**2 / u.AA

# Wavelength range the template is kept over while it is scaled to a 2MASS magnitude (J, H and K).
_TEMPLATE_WL_MIN = 0.8 * u.micron
_TEMPLATE_WL_MAX = 3.0 * u.micron


def _get_telescope_primary_diameter() -> Quantity:
    """Returns the telescope primary diameter from the HISPEC config."""
    return hispec_config.HISPECConfig.telescope_primary_diameter

DEFAULT_MJD_START = 60577.0

def _resolve_simulation_mjd_start(mjd_start: float | None) -> float:
    """Return the MJD of the first ramp read (fixed default when ``mjd_start`` is unset)."""
    if mjd_start is not None:
        return float(mjd_start)
    return float(DEFAULT_MJD_START)


def _load_template(template) -> tuple[Quantity, Quantity]:
    """
    Loads the stellar template and returns its wavelength and flux density, sorted by wavelength.

    The template can be a BT-Settl file name or path, a ``(wave, flux)`` tuple of Quantities, or a
    dict of PHOENIX parameters. The wavelength is returned in microns and the flux in erg/s/cm²/Å,
    over 0.8 to 3 microns.
    """
    if isinstance(template, (str, os.PathLike)):
        wave, flux = load_btsettl_spectrum(get_spectral_template_path(str(template)))
    elif isinstance(template, dict):
        wave, flux = get_phoenix_spectrum(template)
    elif isinstance(template, tuple) and len(template) == 2:
        wave, flux = template
        if not isinstance(wave, Quantity) or not isinstance(flux, Quantity):
            raise TypeError("A (wave, flux) template must be two astropy Quantities.")
    else:
        raise TypeError(
            f"Unsupported template {type(template).__name__}; expected a name, path, (wave, flux) or PHOENIX dict."
        )
    wave = wave.to(u.micron)
    flux = flux.to(_FLUX_UNIT, equivalencies=u.spectral_density(wave))
    order = np.argsort(wave)
    wave, flux = wave[order], flux[order]
    keep = (wave >= _TEMPLATE_WL_MIN) & (wave <= _TEMPLATE_WL_MAX)
    return wave[keep], flux[keep]


def _get_etalon_params(spectrograph: str) -> tuple[float, float]:
    """
    Returns the free spectral range in GHz and the finesse of the spectrograph's etalon.

    The FSR is c / (2 L), with the cavity length L from ``HISPECConfig.etalon_params``.
    """
    params = hispec_config.HISPECConfig.etalon_params[spectrograph]
    fsr = scipy.constants.c / (2 * params["cavity_length"]) / 1e9
    return fsr, params["finesse"]
