"""
This module simulates L0 rate maps (e-/s per detector pixel) from a stellar template.

:func:`make_rate_map` puts the star in fiber 1, optionally the sky in fiber 2 (and added to fiber 1)
and a simultaneous etalon in fiber 3, and returns the noiseless rate map. Each fiber is rendered
onto the detector with :class:`~hispecdrp.simulations.simulate_rate_map.SimulateRateMap`
(``prf_convolution``). :func:`simulate_L0` adds the noise and returns an L0Model, and
:func:`~hispecdrp.simulations.simulate_ramp.simulate_ramp` reads the same rate map out as a ramp.

By default the light is placed on the detector with the ``lfc_wavesol`` of the calibration DB, so
the L1 extracted from the rate map has exactly that wavelength solution. The calibration frames,
including the LFC frames that solution comes from, are rendered with the HDF model's own
wavelengths instead.

The trace calibrations needed to extract the result come from a calibration DB: the simulated one
the tests build with :mod:`hispecdrp.simulations.simulate_cals`, one made by the user, or the
production DB.
"""

from __future__ import annotations

import logging
from typing import Any

import astropy.units as u
import numpy as np
import scipy.constants
from astropy.units import Quantity

from .. import datamodels
from ..datamodels import hispec_config
from ..primitives.utils.spectral_utils import doppler_shift_wave
from ..utils.photometry import resolve_twomass_mag_ab, scale_to_2mass_mag
from ..utils.sky import get_sky_spectrum
from .etalon import make_etalon_transmission
from .simulate_level1 import _get_wavesol
from .simulate_rate_map import SimulateRateMap, get_zemax_wavelength_solution
from .throughput import get_total_throughput
from .utils import (
    _FLUX_UNIT,
    _get_etalon_params,
    _get_sim_berv,
    _load_template,
    _make_sim_meta,
)

logger = logging.getLogger(__name__)

__all__ = ["make_rate_map", "simulate_L0"]


def simulate_L0(
    spectrograph: str,
    template: Any = None,
    mag_ab: float | None = None,
    mag_vega: float | None = None,
    filter_band: str | None = None,
    vel_star: float = 0.0,
    orders: list[int] | None = None,
    meta: dict | None = None,
    exposure_time: float | None = None,
    max_snr: float | None = None,
    wavesol: Any = "lfc",
    blaze: bool = True,
    throughput: bool = True,
    sky_fiber: bool = False,
    etalon_fiber: bool = False,
    tellurics: bool = False,
    seed: int | None = None,
) -> datamodels.L0Model:
    """
    Simulates an L0 rate map of a star and returns it as an L0Model.

    The noiseless rate map comes from :func:`make_rate_map`. The star is scaled to the given 2MASS
    magnitude, Doppler shifted, multiplied by the throughput and rendered in fiber 1. With
    ``sky_fiber``, the sky is added to fiber 1 and also rendered alone in fiber 2. With
    ``etalon_fiber``, an etalon is rendered in fiber 3 and scaled so its brightest pixel equals the
    brightest pixel of fiber 1. The blaze is applied to every fiber. The light lands on the detector
    columns that ``wavesol`` gives its wavelengths.

    The magnitude always sets the flux, in e-/s, of every fiber. Noise is added only when
    ``max_snr`` is given: the exposure time is then chosen so the brightest pixel of fiber 1 has a
    Poisson SNR of ``max_snr``, and Poisson noise for that exposure time is added to all fibers.
    Without ``max_snr`` the rate map is noiseless, its errors are 0, and ``exposure_time`` (0 if
    unset) only goes in the metadata. Read noise is not simulated.

    The star is Doppler shifted by ``vel_star`` and by the exposure's barycentric velocity (BERV),
    which is written to ``meta.target_barycentric_velocity`` so Stage 2 uses the same value. The
    BERV is ``meta['target_barycentric_velocity']`` if given. Otherwise, for a Gaia target, it is
    computed with barycorrpy at ``mjd_start`` plus half of ``exposure_time`` (0 if unset, also
    with ``max_snr``, whose exposure time is only known after rendering). Otherwise it is 0.

    Parameters
    ----------
    spectrograph : str
        The spectrograph, 'BSPEC' or 'RSPEC'.
    template : str, path, tuple or dict
        The stellar template. A str or path is a BT-Settl file name or path. A tuple is
        ``(wavelength, flux)`` as astropy Quantities, with the flux a flux density. A dict holds
        PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_spectrum`.
    mag_ab, mag_vega : float or None
        The 2MASS magnitude of the star, in AB or Vega. One of them is required.
    filter_band : str
        The 2MASS band of the magnitude, 'J', 'H' or 'K'.
    vel_star : float
        The stellar radial velocity in m/s.
    orders : list of int or None
        The echelle orders to simulate, in any order and not necessarily adjacent. The other orders
        are left dark. If None, all orders of the spectrograph are simulated. The L0's
        ``order_start`` and ``order_end`` always describe all orders, since it is a full-detector
        frame.
    meta : dict or None
        Metadata of the exposure, which replace the defaults, such as ``mjd_start`` (a fixed default
        if unset), ``target_gaia_id`` (the Gaia and 2MASS target fields are then filled from the
        catalogs) or ``target_barycentric_velocity`` (the BERV in m/s).
    exposure_time : float or None
        The exposure time in seconds of a noiseless rate map. If None, 0 is used. It can't be
        combined with ``max_snr``.
    max_snr : float or None
        The Poisson SNR of the brightest fiber 1 pixel. If given, the exposure time is set from it
        and Poisson noise is added. It can't be combined with ``exposure_time``.
    wavesol : str, CalibrationModel or None
        The wavelength solution that places the light on the detector. 'lfc' selects the
        ``lfc_wavesol`` from the calibration DB and 'zemax' selects the ``zemax_wavesol``. A cal ID,
        a path or a calibration model is used as is. With None, the HDF model's own wavelengths
        place the light, as in the calibration frames.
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
    if exposure_time is not None and max_snr is not None:
        raise ValueError("Set exposure_time or max_snr, not both.")
    if exposure_time is not None and exposure_time <= 0:
        raise ValueError(f"exposure_time must be positive, got {exposure_time}.")
    if max_snr is not None and max_snr <= 0:
        raise ValueError(f"max_snr must be positive, got {max_snr}.")

    # ---------------- Metadata and BERV ----------------
    meta = _make_sim_meta(spectrograph, meta)
    berv = _get_sim_berv(meta, meta["mjd_start"] + (exposure_time or 0.0) / 2 / 86400)
    meta["target_barycentric_velocity"] = berv

    # ---------------- Noiseless rate map ----------------
    rate, peak_rate_fib1, object_fibers = make_rate_map(
        spectrograph=spectrograph,
        template=template,
        mag_ab=mag_ab,
        mag_vega=mag_vega,
        filter_band=filter_band,
        vel_star=vel_star,
        vel_bc=berv,
        orders=orders,
        meta=meta,
        wavesol=wavesol,
        blaze=blaze,
        throughput=throughput,
        sky_fiber=sky_fiber,
        etalon_fiber=etalon_fiber,
        tellurics=tellurics,
    )

    # ---------------- Noise ----------------
    if max_snr is None:
        if exposure_time is None:
            exposure_time = 0.0
        var_poisson = np.zeros_like(rate)
    else:
        exposure_time = float(max_snr) ** 2 / peak_rate_fib1
        logger.info("max_snr=%.1f gives exposure_time=%.4g s.", max_snr, exposure_time)
        # The PSF interpolation leaves tiny negative rates (< 1e-4 of the peak) between lines and
        # traces. Clip them so they can be Poisson expectations.
        rate = np.clip(rate, 0.0, None)
        rng = np.random.default_rng(seed)
        var_poisson = rate / exposure_time
        rate = rng.poisson(rate * exposure_time) / exposure_time

    # ---------------- Output model ----------------
    meta["exposure_time"] = float(exposure_time)
    meta["mjd_mid"] = meta["mjd_start"] + exposure_time / 2 / 86400
    meta["noiseless"] = max_snr is None
    meta["object_fiber1"] = object_fibers[1]
    meta["object_fiber2"] = object_fibers[2]
    meta["object_fiber3"] = object_fibers[3]
    model_L0 = datamodels.L0Model(
        rate=rate.astype(np.float32),
        rate_err=np.sqrt(var_poisson).astype(np.float32),
        rate_var_rnoise=np.zeros(rate.shape, dtype=np.float32),
        rate_var_poisson=var_poisson.astype(np.float32),
        dq=np.zeros(rate.shape, dtype=np.uint32),
        mid_time=np.full(rate.shape, meta["mjd_mid"]),
        meta=meta,
    )
    return model_L0


def make_rate_map(
    spectrograph: str,
    template: Any = None,
    mag_ab: float | None = None,
    mag_vega: float | None = None,
    filter_band: str | None = None,
    vel_star: float = 0.0,
    vel_bc: float = 0.0,
    orders: list[int] | None = None,
    meta: dict | None = None,
    wavesol: Any = "lfc",
    blaze: bool = True,
    throughput: bool = True,
    sky_fiber: bool = False,
    etalon_fiber: bool = False,
    tellurics: bool = False,
) -> tuple[np.ndarray, float, dict[int, str]]:
    """
    Renders a star, and optionally the sky and an etalon, onto the detector and returns the
    noiseless rate map with the fiber labels.

    The star is scaled to the given 2MASS magnitude, Doppler shifted, multiplied by the throughput
    and rendered in fiber 1. With ``sky_fiber``, the sky is added to fiber 1 and also rendered alone
    in fiber 2. With ``etalon_fiber``, an etalon is rendered in fiber 3 and scaled so its brightest
    pixel equals the brightest pixel of fiber 1. The blaze is applied to every fiber. The light lands
    on the detector columns that ``wavesol`` gives its wavelengths.

    The parameters are those of :func:`simulate_L0`, except these two:

    vel_bc : float
        The barycentric velocity in m/s of the Doppler shift, as in
        :func:`~hispecdrp.primitives.utils.spectral_utils.doppler_shift_wave`. The simulators
        pass the exposure's BERV.
    meta : dict or None
        The exposure's metadata, used only to select ``wavesol`` from the calibration DB.

    Returns
    -------
    rate : np.ndarray
        The noiseless rate map of the full detector in e-/s per pixel, with shape (Nrows, Ncols).
    peak_rate_fib1 : float
        The rate of the brightest fiber 1 pixel in e-/s, which sets the exposure time for a given
        ``max_snr``.
    object_fibers : dict
        The ``object_fiber`` label of each fiber, keyed by fiber number: 'SCIENCE', 'SKY' or
        'BLOCKED', and 'ETALON-B', 'ETALON-R' or 'BLOCKED'.
    """
    spectrograph = spectrograph.upper()

    # ---------------- Validate options ----------------
    if template is None:
        raise ValueError("A stellar template is required.")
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

    # ---------------- Wavelength solution ----------------
    wavesol_model = None
    if wavesol is not None:
        wavesol_model = _get_wavesol(wavesol, datamodels.L0Model(meta=_make_sim_meta(spectrograph, meta)))

    # ---------------- Fiber 1: star (+ sky) ----------------
    star_wave, star_flux = _load_template(template)
    star_flux = scale_to_2mass_mag(star_wave, star_flux, mag_ab=mag_ab, filter_band=filter_band)
    star_wave = doppler_shift_wave(star_wave, vel_star, vel_bc)
    keep = (star_wave >= wl_min) & (star_wave <= wl_max)
    wave1, flux1 = star_wave[keep], star_flux[keep]

    if sky_fiber:
        sky_wave, sky_flux = get_sky_spectrum(resolution=3e5)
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
    rate1 = _render_fiber(spectrograph, orders, 1, wave1, flux1, blaze, wavesol_model)
    rate = rate1.copy()

    # ---------------- Fiber 2: sky ----------------
    if sky_fiber:
        if throughput:
            sky_flux = sky_flux * get_total_throughput(sky_wave)
        rate += _render_fiber(spectrograph, orders, 2, sky_wave, sky_flux, blaze, wavesol_model)

    # ---------------- Fiber 3: etalon ----------------
    if etalon_fiber:
        etalon_wave, etalon_flux = _make_etalon_spectrum(spectrograph, wl_min, wl_max)
        rate3 = _render_fiber(spectrograph, orders, 3, etalon_wave, etalon_flux, blaze, wavesol_model)
        rate += rate3 * (rate1.max() / rate3.max())

    object_fibers = {
        1: "SCIENCE",
        2: "SKY" if sky_fiber else "BLOCKED",
        3: f"ETALON-{spectrograph[0]}" if etalon_fiber else "BLOCKED",
    }
    return rate, float(rate1.max()), object_fibers


def _get_wavelength_range(spectrograph: str, orders: list[int]) -> tuple[Quantity, Quantity]:
    """
    Returns the shortest and longest wavelengths that fall on the detector in the given orders.

    The range covers all three fibers of the HDF model's wavelength solution and is padded by 0.5%
    on each side.
    """
    wavesol = get_zemax_wavelength_solution(spectrograph)
    waves = np.concatenate([wavesol[fiber][order]["wavelength"] for fiber in wavesol for order in orders])
    return 0.995 * waves.min() * u.micron, 1.005 * waves.max() * u.micron


def _make_wavelength_grid(wl_min: Quantity, wl_max: Quantity, resolution: float) -> Quantity:
    """Returns a wavelength grid from wl_min to wl_max with a constant resolving power, in microns."""
    log_wave = np.arange(np.log(wl_min.to_value(u.micron)), np.log(wl_max.to_value(u.micron)), 1.0 / resolution)
    return np.exp(log_wave) * u.micron


def _make_etalon_spectrum(spectrograph: str, wl_min: Quantity, wl_max: Quantity) -> tuple[Quantity, Quantity]:
    """
    Returns the spectrum of the spectrograph's etalon from wl_min to wl_max.

    The spectrum is the Airy transmission of :func:`~hispecdrp.simulations.etalon.make_etalon_transmission`,
    with the FSR and finesse from ``HISPECConfig.etalon_params`` and a peak of 1 erg/s/cm²/Å. The
    grid has about 7 samples per line FWHM (FSR / finesse) at the shortest wavelength.
    """
    fsr, finesse = _get_etalon_params(spectrograph)
    fwhm_hz = fsr * 1e9 / finesse
    nu_max = scipy.constants.c / wl_min.to_value(u.m)
    wave = _make_wavelength_grid(wl_min, wl_max, resolution=7 * nu_max / fwhm_hz)
    flux = make_etalon_transmission(wave.to_value(u.micron), fsr, finesse)
    return wave, flux * _FLUX_UNIT


def _render_fiber(
    spectrograph: str,
    orders: list[int],
    fiber: int,
    wave: Quantity,
    flux: Quantity,
    blaze: bool,
    wavesol: datamodels.CalibrationModel | None,
) -> np.ndarray:
    """
    Renders one fiber's spectrum onto the detector and returns the rate map in photons/s per pixel.

    The flux density is multiplied by the telescope area and rendered with
    :meth:`SimulateRateMap.create_native_rate_map` in the given orders, with the light placed by
    the wavelength solution ``wavesol``, or by the HDF model if it is None.
    """
    srm = SimulateRateMap(spectrograph)
    srm.set_fiber_spectrum(wave, flux, fiber=fiber, continuous=True)
    return srm.create_native_rate_map(apply_blaze=blaze, wavesol=wavesol, orders=orders)


