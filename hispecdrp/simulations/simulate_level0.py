"""
This module simulates L0 rate maps (e-/s per detector pixel) from a stellar template.

:func:`simulate_L0` puts the star in fiber 1, optionally the sky in fiber 2 (and added to fiber 1)
and a simultaneous etalon in fiber 3. Each fiber is rendered onto the detector with
:class:`~hispecdrp.simulations.simulate_rate_map.SimulateRateMap` (``prf_convolution``).

The trace calibrations needed to extract the result come from a calibration DB: the simulated one
the tests build with :mod:`hispecdrp.simulations.simulate_cals`, one made by the user, or the
production DB.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import astropy.units as u
import numpy as np
import scipy.constants
from astropy.units import Quantity

from .. import datamodels
from ..datamodels import hispec_config
from ..primitives.utils.sky import get_sky_spectrum
from ..primitives.utils.spectral_utils import doppler_shift_wave
from ..utils.photometry import resolve_twomass_mag_ab, scale_to_2mass_mag
from ..utils.spectral_template_utils import get_spectral_template_path, load_btsettl_spectrum
from .phoenix import get_phoenix_spectrum
from .simulate_rate_map import SimulateRateMap
from .throughput import get_total_throughput
from .utils import _resolve_simulation_mjd_start

logger = logging.getLogger(__name__)

__all__ = ["simulate_L0"]

# Template flux density unit (what load_btsettl_spectrum returns).
_FLUX_UNIT = u.erg / u.s / u.cm**2 / u.AA

# Wavelength range the template is kept over while it is scaled to a 2MASS magnitude (J, H and K).
_TEMPLATE_WL_MIN = 0.8 * u.micron
_TEMPLATE_WL_MAX = 3.0 * u.micron


def simulate_L0(
    spectrograph: str,
    template: Any = None,
    mag_ab: float | None = None,
    mag_vega: float | None = None,
    filter_band: str | None = None,
    vel_star: float = 0.0,
    vel_bc: float = 0.0,
    orders: list[int] | None = None,
    mjd_start: float | None = None,
    exposure_time: float | None = None,
    max_snr: float | None = None,
    blaze: bool = True,
    throughput: bool = True,
    sky_fiber: bool = False,
    etalon_fiber: bool = False,
    tellurics: bool = False,
    seed: int | None = None,
) -> datamodels.L0Model:
    """
    Simulates an L0 rate map of a star and returns it as an L0Model.

    The star is scaled to the given 2MASS magnitude, Doppler shifted, multiplied by the throughput
    and rendered in fiber 1. With ``sky_fiber``, the sky is added to fiber 1 and also rendered alone
    in fiber 2. With ``etalon_fiber``, an etalon is rendered in fiber 3 and scaled so its brightest
    pixel equals the brightest pixel of fiber 1. The blaze is applied to every fiber.

    The magnitude always sets the flux, in e-/s, of every fiber. Noise is added only when
    ``max_snr`` is given: the exposure time is then chosen so the brightest pixel of fiber 1 has a
    Poisson SNR of ``max_snr``, and Poisson noise for that exposure time is added to all fibers.
    Without ``max_snr`` the rate map is noiseless and ``exposure_time`` (60 s if unset) only goes
    in the metadata. Read noise is not simulated.

    Parameters
    ----------
    spectrograph : str
        The spectrograph, 'BSPEC' or 'RSPEC'.
    template : str, path, tuple or dict
        The stellar template. A str or path is a BT-Settl file name or path. A tuple is
        ``(wavelength, flux)`` as astropy Quantities, with the flux a flux density. A dict holds
        PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.simulations.phoenix.get_phoenix_spectrum`.
    mag_ab, mag_vega : float or None
        The 2MASS magnitude of the star, in AB or Vega. One of them is required.
    filter_band : str
        The 2MASS band of the magnitude, 'J', 'H' or 'K'.
    vel_star : float
        The stellar radial velocity in m/s.
    vel_bc : float
        The barycentric velocity in m/s.
    orders : list of int or None
        The echelle orders to simulate, in any order and not necessarily adjacent. The other orders
        are left dark. If None, all orders of the spectrograph are simulated. The L0's
        ``order_start`` and ``order_end`` always describe all orders, since it is a full-detector
        frame.
    mjd_start : float or None
        The MJD of the start of the exposure. If None, a fixed default is used.
    exposure_time : float or None
        The exposure time in seconds of a noiseless rate map. If None, 60 s is used. It can't be
        combined with ``max_snr``.
    max_snr : float or None
        The Poisson SNR of the brightest fiber 1 pixel. If given, the exposure time is set from it
        and Poisson noise is added. It can't be combined with ``exposure_time``.
    blaze : bool
        Whether to apply the sinc² blaze of the HDF model.
    throughput : bool
        Whether to apply the telescope and instrument throughput to the star and the sky.
    sky_fiber : bool
        Whether to add the sky to fiber 1 and render it alone in fiber 2.
    etalon_fiber : bool
        Whether to render a simultaneous etalon in fiber 3.
    tellurics : bool
        Whether to apply telluric absorption. This is not implemented yet.
    seed : int or None
        The seed of the random number generator for the noise.

    Returns
    -------
    L0Model
        The simulated rate map in e-/s per pixel.
    """
    spectrograph = spectrograph.upper()

    # ---------------- Validate options ----------------
    if template is None:
        raise ValueError("A stellar template is required.")
    if exposure_time is not None and max_snr is not None:
        raise ValueError("Set exposure_time or max_snr, not both.")
    if exposure_time is not None and exposure_time <= 0:
        raise ValueError(f"exposure_time must be positive, got {exposure_time}.")
    if max_snr is not None and max_snr <= 0:
        raise ValueError(f"max_snr must be positive, got {max_snr}.")
    if tellurics:
        raise NotImplementedError("Tellurics are not implemented yet.")
    mag_ab, filter_band = resolve_twomass_mag_ab(mag_ab=mag_ab, mag_vega=mag_vega, filter_band=filter_band)
    if mag_ab is None:
        raise ValueError("Give the star's magnitude with mag_ab or mag_vega, and filter_band.")

    all_orders = hispec_config.HISPECConfig.get_order_list(spectrograph)
    if orders is None:
        orders = all_orders
    unknown_orders = sorted(set(orders) - set(all_orders))
    if unknown_orders:
        raise ValueError(f"Orders {unknown_orders} are not {spectrograph} orders ({all_orders[0]} to {all_orders[-1]}).")
    wl_min, wl_max = _get_wavelength_range(spectrograph, orders)

    # ---------------- Fiber 1: star (+ sky) ----------------
    star_wave, star_flux = _load_template(template)
    star_flux = scale_to_2mass_mag(star_wave, star_flux, mag_ab=mag_ab, filter_band=filter_band)
    star_wave = doppler_shift_wave(star_wave, vel_star, vel_bc)
    keep = (star_wave >= wl_min) & (star_wave <= wl_max)
    wave1, flux1 = star_wave[keep], star_flux[keep]

    if sky_fiber:
        sky_wave, sky_flux = get_sky_spectrum()
        keep = (sky_wave >= wl_min) & (sky_wave <= wl_max)
        sky_wave, sky_flux = sky_wave[keep], sky_flux[keep].to(_FLUX_UNIT)
        # Sum the star and the sky on the union of their grids, so neither loses resolution. Each
        # is zero outside its own wavelength range.
        grid = np.union1d(wave1.to_value(u.micron), sky_wave.to_value(u.micron))
        flux1 = (
            np.interp(grid, wave1.to_value(u.micron), flux1.to_value(_FLUX_UNIT), left=0.0, right=0.0)
            + np.interp(grid, sky_wave.to_value(u.micron), sky_flux.value, left=0.0, right=0.0)
        ) * _FLUX_UNIT
        wave1 = grid * u.micron

    if throughput:
        flux1 = flux1 * get_total_throughput(wave1)
    rate1 = _render_fiber(spectrograph, orders, 1, wave1, flux1, blaze)
    rate = rate1.copy()

    # ---------------- Fiber 2: sky ----------------
    if sky_fiber:
        if throughput:
            sky_flux = sky_flux * get_total_throughput(sky_wave)
        rate += _render_fiber(spectrograph, orders, 2, sky_wave, sky_flux, blaze)

    # ---------------- Fiber 3: etalon ----------------
    if etalon_fiber:
        etalon_wave, etalon_flux = _make_etalon_spectrum(spectrograph, wl_min, wl_max)
        rate3 = _render_fiber(spectrograph, orders, 3, etalon_wave, etalon_flux, blaze)
        rate += rate3 * (rate1.max() / rate3.max())

    # ---------------- Noise ----------------
    if max_snr is None:
        if exposure_time is None:
            exposure_time = 60.0
        var_poisson = np.zeros_like(rate)
    else:
        exposure_time = float(max_snr) ** 2 / rate1.max()
        logger.info("max_snr=%.1f gives exposure_time=%.4g s.", max_snr, exposure_time)
        # The PSF interpolation leaves tiny negative rates (< 1e-4 of the peak) between lines and
        # traces. Clip them so they can be Poisson expectations.
        rate = np.clip(rate, 0.0, None)
        rng = np.random.default_rng(seed)
        var_poisson = rate / exposure_time
        rate = rng.poisson(rate * exposure_time) / exposure_time

    # ---------------- Output model ----------------
    mjd_start = _resolve_simulation_mjd_start(mjd_start)
    meta = _make_meta(spectrograph, all_orders, mjd_start)
    meta["exposure_time"] = float(exposure_time)
    meta["object_fiber1"] = "SCIENCE"
    meta["object_fiber2"] = "SKY" if sky_fiber else "BLOCKED"
    meta["object_fiber3"] = f"ETALON-{spectrograph[0]}" if etalon_fiber else "BLOCKED"
    model_L0 = datamodels.L0Model(
        rate=rate.astype(np.float32),
        rate_err=np.sqrt(var_poisson).astype(np.float32),
        rate_var_rnoise=np.zeros(rate.shape, dtype=np.float32),
        rate_var_poisson=var_poisson.astype(np.float32),
        dq=np.zeros(rate.shape, dtype=np.uint32),
        mid_time=np.full(rate.shape, mjd_start + meta["exposure_time"] / 2 / 86400),
        meta=meta,
    )
    return model_L0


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


def _get_wavelength_range(spectrograph: str, orders: list[int]) -> tuple[Quantity, Quantity]:
    """
    Returns the shortest and longest wavelengths that fall on the detector in the given orders.

    The range covers all three fibers of the HDF model's wavelength solution and is padded by 0.5%
    on each side.
    """
    wavesol = SimulateRateMap._instrument_wavelength_solution(spectrograph)
    waves = np.concatenate([wavesol[fiber][order]["wavelength"] for fiber in wavesol for order in orders])
    return 0.995 * waves.min() * u.micron, 1.005 * waves.max() * u.micron


def _make_wavelength_grid(wl_min: Quantity, wl_max: Quantity, resolution: float) -> Quantity:
    """Returns a wavelength grid from wl_min to wl_max with a constant resolving power, in microns."""
    log_wave = np.arange(np.log(wl_min.to_value(u.micron)), np.log(wl_max.to_value(u.micron)), 1.0 / resolution)
    return np.exp(log_wave) * u.micron


def _make_etalon_spectrum(spectrograph: str, wl_min: Quantity, wl_max: Quantity) -> tuple[Quantity, Quantity]:
    """
    Returns the spectrum of an etalon with Gaussian lines, from wl_min to wl_max.

    The lines sit at integer multiples of the free spectral range, FSR = c / (2 L), where L is the
    cavity length from ``HISPECConfig.etalon_params``. Each line is a Gaussian in frequency with a
    FWHM of FSR / finesse and a peak of 1 erg/s/cm²/Å. The grid samples each line's sigma at least
    three times.
    """
    params = hispec_config.HISPECConfig.etalon_params[spectrograph]
    fsr = scipy.constants.c / (2 * params["cavity_length"])
    sigma = fsr / params["finesse"] / (2 * np.sqrt(2 * np.log(2)))
    nu_max = scipy.constants.c / wl_min.to_value(u.m)
    wave = _make_wavelength_grid(wl_min, wl_max, resolution=3 * nu_max / sigma)
    nu = scipy.constants.c / wave.to_value(u.m)
    flux = np.exp(-0.5 * ((nu - np.round(nu / fsr) * fsr) / sigma) ** 2)
    return wave, flux * _FLUX_UNIT


def _render_fiber(
    spectrograph: str,
    orders: list[int],
    fiber: int,
    wave: Quantity,
    flux: Quantity,
    blaze: bool,
) -> np.ndarray:
    """
    Renders one fiber's spectrum onto the detector and returns the rate map in photons/s per pixel.

    The flux density is multiplied by the telescope area and rendered with
    :meth:`SimulateRateMap.create_native_rate_map` (``prf_convolution``) in the given orders.
    """
    srm = SimulateRateMap()
    srm.bspec_orders = orders
    srm.rspec_orders = orders
    srm.set_fiber_spectrum(fiber_number=fiber, spectrum_wavelengths=wave, spectrum_flux=flux, continuous=True)
    return srm.create_native_rate_map(
        spectrograph=spectrograph, method="prf_convolution", apply_blaze=blaze, save=False,
    )


def _make_meta(spectrograph: str, orders: list[int], mjd_start: float) -> dict:
    """Returns the basic metadata of the simulated L0."""
    return {
        "spectrograph": spectrograph,
        "instrument_name": "HISPEC",
        "exposure_type": "SPEC",
        "order_start": orders[0],
        "order_end": orders[-1],
        "mjd_start": mjd_start,
    }
