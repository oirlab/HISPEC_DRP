"""
This module simulates L0 rate maps (e-/s per detector pixel) of a science target, the sky and the
calibration sources.

:func:`make_rate_map` puts one of the science target, the sky, an etalon, the LFC and the hollow
cathode lamp (HCL) in each fiber, and returns the noiseless rate map. Each source is rendered onto
the detector with :class:`~hispecdrp.simulations.simulate_rate_map.SimulateRateMap`.
:func:`simulate_L0` adds the noise and returns an L0Model, and
:func:`~hispecdrp.simulations.simulate_ramp.simulate_ramp` reads the same rate map out as a ramp.

By default the light is placed on the detector with the ``lfc_wavesol`` of the calibration DB, so
the L1 extracted from the rate map has exactly that wavelength solution. The calibration frames,
including the LFC frames that solution comes from, are rendered with the HDF model's own
wavelengths instead.

The trace calibrations needed to extract the result must match the HDF model, such as the Zemax
calibrations of :func:`~hispecdrp.simulations.simulate_cals.get_zemax_sim_cal_paths`, which
:func:`~hispecdrp.simulations.e2e.run_e2e_sim_stellar_rv` uses by default.
"""

import logging
from typing import Any

import astropy.units as u
from astropy.units import Quantity
import numpy as np
import scipy.constants

from .. import datamodels
from ..datamodels import hispec_config
from ..primitives.telluric_correction.telluric_models import get_telluric_transmission
from ..primitives.utils.spectral_utils import doppler_shift_wave
from ..utils.photometry import resolve_twomass_mag_ab, scale_to_2mass_mag
from ..utils.sky import get_sky_spectrum
from .etalon import make_etalon_transmission
from .simulate_level1 import _get_wavesol
from .simulate_rate_map import (
    SimulateRateMap,
    get_zemax_trace_positions,
    get_zemax_wavelength_solution,
)
from .throughput import get_total_throughput
from .utils import (
    _FLUX_UNIT,
    _get_etalon_params,
    _get_fiber_sources,
    _get_line_list,
    _get_object_fiber_labels,
    _get_sim_berv,
    _load_template,
    _make_sim_meta,
)


logger = logging.getLogger(__name__)

__all__ = ["make_rate_map", "simulate_L0"]

# The width in pixels of the box around each order's Zemax trace that is summed in each detector
# row for the 1D spectrum of a science fiber (see make_rate_map). Set by the user on 2026-12-29.
# For BSPEC it holds 99.3% to 99.6% of each order's flux.
_SPECTRUM_BOX_WIDTH = 10


def simulate_L0(
    spectrograph: str,
    template: Any = None,
    mag_ab: float | None = None,
    mag_vega: float | None = None,
    filter_band: str | None = None,
    vel_target: float = 0.0,
    orders: list[int] | None = None,
    meta: dict | None = None,
    exposure_time: float | None = None,
    max_snr: float | None = None,
    snr: float | None = None,
    wavesol: Any = "lfc",
    fibers: dict | None = None,
    include_sky: bool = False,
    include_tellurics: bool = False,
    include_blaze: bool = True,
    include_throughput: bool = True,
    seed: int | None = None,
) -> datamodels.L0Model:
    """
    Simulates an L0 rate map of a science target, the sky and the calibration sources and returns
    it as an L0Model.

    The noiseless rate map comes from :func:`make_rate_map`, which puts the source ``fibers``
    gives in each fiber. The light lands on the detector columns that ``wavesol`` gives its
    wavelengths.

    With a science target, its magnitude sets the flux, in e-/s, of every fiber. Noise is added
    only when ``max_snr`` or ``snr`` is given: the exposure time is then chosen so the brightest
    pixel of the science fibers (of all fibers without a science fiber) has a Poisson SNR of
    ``max_snr``, or so the 1D spectrum of the science fibers has an average Poisson SNR of ``snr``
    per spectral pixel, and Poisson noise for that exposure time is added to all fibers. The 1D
    spectrum is the noiseless rate map of each science fiber summed in each detector row over a
    10-pixel box centred on each order's Zemax trace, which holds about 99% of the order's flux.
    Its average SNR for an exposure time t is mean(sqrt(rate * t)) over its pixels.
    Without ``max_snr`` and ``snr`` the rate map is noiseless, its errors are 0, and
    ``exposure_time`` (0 if unset) goes in the metadata and sets the time of the BERV. Read noise
    is not simulated.

    The science target is Doppler shifted by ``vel_target`` and by the exposure's barycentric
    velocity (BERV),
    which is written to ``meta.target_barycentric_velocity`` so Stage 2 uses the same value. The
    BERV is ``meta['target_barycentric_velocity']`` if given. Otherwise, for a Gaia target, it is
    computed with barycorrpy at ``mjd_start`` plus half of ``exposure_time`` (0 if unset, also
    with ``max_snr`` or ``snr``, whose exposure time is only known after rendering). Otherwise it
    is 0.

    Parameters
    ----------
    spectrograph : str
        The spectrograph, 'BSPEC' or 'RSPEC'.
    template : dict, tuple or None
        The template of the science target. A tuple is ``(wavelength, flux)`` as astropy
        Quantities, with the flux a flux density. A dict holds PHOENIX parameters (``teff``,
        ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_template`. It is required when a
        fiber holds the science target, and only then.
    mag_ab, mag_vega : float or None
        The 2MASS magnitude of the science target, in AB or Vega. One of them is required with a
        template.
    filter_band : str
        The 2MASS band of the magnitude, 'J', 'H' or 'K'.
    vel_target : float
        The radial velocity of the science target in m/s.
    orders : list of int or None
        The echelle orders to simulate, in any order and not necessarily adjacent. The other orders
        are left dark. If None, all orders of the spectrograph are simulated. The L0's
        ``order_start`` and ``order_end`` always describe all orders, since it is a full-detector
        frame.
    meta : dict or None
        Metadata of the exposure, which replace the defaults, such as ``mjd_start`` (a fixed default
        if unset), ``target_gaia_id`` (the Gaia and 2MASS target fields are then filled from the
        catalogs), ``target_barycentric_velocity`` (the BERV in m/s), or ``airmass_start`` and
        ``airmass_end`` (required with ``include_tellurics``).
    exposure_time : float or None
        The exposure time in seconds of a noiseless rate map, which also sets the time of the
        BERV. If None, 0 is used. It can't be combined with ``max_snr`` or ``snr``.
    max_snr : float or None
        The Poisson SNR of the brightest pixel of the science fibers, or of all fibers without a
        science fiber. If given, the exposure time is set from it and Poisson noise is added. It
        can't be combined with ``exposure_time`` or ``snr``.
    snr : float or None
        The average Poisson SNR per spectral pixel of the 1D spectrum of the science fibers. If
        given, the exposure time is set from it and Poisson noise is added. It needs a science
        fiber, and can't be combined with ``exposure_time`` or ``max_snr``.
    wavesol : str, CalibrationModel or None
        The wavelength solution that places the light on the detector. 'lfc' selects the
        ``lfc_wavesol`` from the calibration DB and 'zemax' selects the ``zemax_wavesol``. A cal ID,
        a path or a calibration model is used as is. With None, the HDF model's own wavelengths
        place the light, as in the calibration frames.
    fibers : dict or None
        The source of each fiber, as for :func:`make_rate_map`. If None, the science target is put
        alone in fiber 1.
    include_sky : bool
        Whether to add the sky to each 'science' fiber.
    include_tellurics : bool
        Whether to multiply the science target by the telluric transmission of
        :func:`~hispecdrp.primitives.telluric_correction.telluric_models.get_telluric_transmission`
        at the mean of ``meta['airmass_start']`` and ``meta['airmass_end']``, which are then
        required. The sky is not multiplied by it.
    include_blaze : bool
        Whether to apply the sinc² blaze of the HDF model to every fiber.
    include_throughput : bool
        Whether to apply the telescope and instrument throughput to the science target and the sky.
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
    if snr is not None and (exposure_time is not None or max_snr is not None):
        raise ValueError("Set snr without exposure_time or max_snr.")
    if snr is not None and snr <= 0:
        raise ValueError(f"snr must be positive, got {snr}.")

    # ---------------- Metadata and BERV ----------------
    meta = _make_sim_meta(spectrograph, meta)
    berv = _get_sim_berv(meta, meta["mjd_start"] + (exposure_time or 0.0) / 2 / 86400)
    meta["target_barycentric_velocity"] = berv

    # ---------------- Noiseless rate map ----------------
    rate, peak_rate, object_fibers, spectrum_rate = make_rate_map(
        spectrograph=spectrograph,
        template=template,
        mag_ab=mag_ab,
        mag_vega=mag_vega,
        filter_band=filter_band,
        vel_target=vel_target,
        vel_bc=berv,
        orders=orders,
        meta=meta,
        wavesol=wavesol,
        fibers=fibers,
        include_sky=include_sky,
        include_tellurics=include_tellurics,
        include_blaze=include_blaze,
        include_throughput=include_throughput,
        return_spectrum_rate=snr is not None,
    )

    # ---------------- Noise ----------------
    noiseless = max_snr is None and snr is None
    if noiseless:
        if exposure_time is None:
            exposure_time = 0.0
        var_poisson = np.zeros_like(rate)
    else:
        if max_snr is not None:
            exposure_time = float(max_snr) ** 2 / peak_rate
            logger.info("max_snr=%.1f gives exposure_time=%.4g s.", max_snr, exposure_time)
        else:
            exposure_time = (snr / np.mean(np.sqrt(spectrum_rate))) ** 2
            logger.info("snr=%.1f gives exposure_time=%.4g s.", snr, exposure_time)
        # The PSF interpolation leaves tiny negative rates (< 1e-4 of the peak) between lines and
        # traces. Clip them so they can be Poisson expectations.
        rate = np.clip(rate, 0.0, None)
        rng = np.random.default_rng(seed)
        var_poisson = rate / exposure_time
        rate = rng.poisson(rate * exposure_time) / exposure_time

    # ---------------- Output model ----------------
    meta["exposure_time"] = float(exposure_time)
    meta["mjd_mid"] = meta["mjd_start"] + exposure_time / 2 / 86400
    meta["noiseless"] = noiseless
    for fiber, label in object_fibers.items():
        meta[f"object_fiber{fiber}"] = label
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
    vel_target: float = 0.0,
    vel_bc: float = 0.0,
    orders: list[int] | None = None,
    meta: dict | None = None,
    wavesol: Any = "lfc",
    fibers: dict | None = None,
    include_sky: bool = False,
    include_tellurics: bool = False,
    include_blaze: bool = True,
    include_throughput: bool = True,
    return_spectrum_rate: bool = False,
) -> tuple[np.ndarray, float, dict[int, str], np.ndarray | None]:
    """
    Renders the science target, the sky, an etalon, the LFC or the hollow cathode lamp (HCL) in
    each fiber onto the detector and returns the noiseless rate map with the fiber labels.

    ``fibers`` says which source goes in which fiber, and each source is rendered on its own and
    added to the rate map. The science target is scaled to the given 2MASS magnitude, Doppler
    shifted, multiplied by the telluric transmission with ``include_tellurics``, and multiplied by
    the throughput. The sky is the sky emission spectrum, multiplied by the throughput, and with
    ``include_sky`` it is also added to each science fiber. The etalon is its Airy transmission
    with a peak of 1 erg/s/cm²/Å. The LFC and the HCL are unresolved lines with the rates of
    :func:`~hispecdrp.simulations.simulate_cals.make_lfc_L0` and
    :func:`~hispecdrp.simulations.simulate_cals.make_hcl_L0`. The blaze is applied to every source.
    Each etalon, LFC and HCL source is scaled so its brightest pixel equals the brightest pixel of
    the science fibers, or without a science fiber, the brightest pixel of the brightest
    calibration source. The light lands on the detector columns that ``wavesol`` gives its
    wavelengths.

    The parameters are those of :func:`simulate_L0`, except these four:

    vel_bc : float
        The barycentric velocity in m/s of the Doppler shift, as in
        :func:`~hispecdrp.primitives.utils.spectral_utils.doppler_shift_wave`. The simulators
        pass the exposure's BERV.
    meta : dict or None
        The exposure's metadata, used to select ``wavesol`` from the calibration DB and, with
        ``include_tellurics``, for ``airmass_start`` and ``airmass_end``.
    fibers : dict or None
        The source of each fiber: a fiber number maps to 'science', 'sky', 'etalon', 'lfc' or
        'hcl'. For example ``{1: 'science', 2: 'sky', 3: 'etalon'}`` puts the science target in
        fiber 1, the sky in fiber 2 and an etalon in fiber 3. The fibers left out are dark. If
        None, the science target is put alone in fiber 1. Each fiber's ``object_fiber`` label
        comes from its source.
    return_spectrum_rate : bool
        Whether to also return the 1D spectrum of the science fibers, which then needs a science
        fiber.

    Returns
    -------
    rate : np.ndarray
        The noiseless rate map of the full detector in e-/s per pixel, with shape (Nrows, Ncols).
    peak_rate : float
        The rate in e-/s of the brightest pixel of the science fibers, or of the whole rate map
        without a science fiber, which sets the exposure time for a given ``max_snr``.
    object_fibers : dict
        The ``object_fiber`` label of each fiber, keyed by fiber number, such as 'SCIENCE', 'SKY',
        'ETALON-B', 'LFC-B', 'HCL' or 'BLOCKED'.
    spectrum_rate : np.ndarray or None
        With ``return_spectrum_rate``, the 1D spectrum of the science fibers in e-/s per spectral
        pixel: the noiseless rate map of each science fiber summed in each detector row over a
        10-pixel box centred on each order's Zemax trace, with shape (Nfibers, Norders, Nrows).
        The science fibers and orders are in the order of ``fibers`` and ``orders``. Otherwise
        None.
    """
    spectrograph = spectrograph.upper()

    # ---------------- Validate options ----------------
    fiber_sources = _get_fiber_sources(fibers, include_sky)
    science_fibers = [fiber for fiber, sources in fiber_sources.items() if sources[0] == "science"]
    if return_spectrum_rate and len(science_fibers) == 0:
        raise ValueError(
            "The 1D spectrum of the science fibers needs a fiber with the science target.",
        )
    if len(science_fibers) > 0 and template is None:
        raise ValueError(f"Fibers {science_fibers} hold the science target, so give a template.")
    if len(science_fibers) == 0 and template is not None:
        raise ValueError("A template is given, but no fiber holds the science target.")
    if template is not None:
        mag_ab, filter_band = resolve_twomass_mag_ab(
            mag_ab=mag_ab,
            mag_vega=mag_vega,
            filter_band=filter_band,
        )
        if mag_ab is None:
            raise ValueError(
                "Give the science target's magnitude with mag_ab or mag_vega, and filter_band.",
            )
    used_sources = set()
    for sources in fiber_sources.values():
        used_sources.update(sources)

    all_orders = hispec_config.HISPECConfig.get_order_list(spectrograph)
    if orders is None:
        orders = all_orders
    unknown_orders = sorted(set(orders) - set(all_orders))
    if unknown_orders:
        raise ValueError(
            f"Orders {unknown_orders} are not {spectrograph} orders ({all_orders[0]} to {all_orders[-1]}).",
        )
    wl_min, wl_max = _get_wavelength_range(spectrograph, orders)

    # ---------------- Wavelength solution ----------------
    wavesol_model = None
    if wavesol is not None:
        wavesol_model = _get_wavesol(
            wavesol,
            datamodels.L0Model(meta=_make_sim_meta(spectrograph, meta)),
        )

    # ---------------- Input spectra ----------------
    # Each source's wavelengths, flux and whether it is a continuous spectrum (a flux density) or
    # a line list (a rate per line).
    spectra = {}
    if "science" in used_sources:
        target_wave, target_flux = _load_template(template)
        target_flux = scale_to_2mass_mag(
            target_wave,
            target_flux,
            mag_ab=mag_ab,
            filter_band=filter_band,
        )
        target_wave = doppler_shift_wave(target_wave, vel_target, vel_bc)
        keep = (target_wave >= wl_min) & (target_wave <= wl_max)
        target_wave, target_flux = target_wave[keep], target_flux[keep]
        if include_tellurics:
            airmass = np.mean([meta["airmass_start"], meta["airmass_end"]])
            telluric_wave, telluric_transmission = get_telluric_transmission(airmass)
            target_flux = target_flux * np.interp(
                target_wave.to_value(u.micron),
                telluric_wave,
                telluric_transmission,
            )
        if include_throughput:
            target_flux = target_flux * get_total_throughput(spectrograph, target_wave)
        spectra["science"] = (target_wave, target_flux, True)
    if "sky" in used_sources:
        sky_wave, sky_flux = get_sky_spectrum(resolution=3e5)
        keep = (sky_wave >= wl_min) & (sky_wave <= wl_max)
        sky_wave, sky_flux = sky_wave[keep], sky_flux[keep].to(_FLUX_UNIT)
        if include_throughput:
            sky_flux = sky_flux * get_total_throughput(spectrograph, sky_wave)
        spectra["sky"] = (sky_wave, sky_flux, True)
    if "etalon" in used_sources:
        etalon_wave, etalon_flux = _make_etalon_spectrum(spectrograph, wl_min, wl_max)
        spectra["etalon"] = (etalon_wave, etalon_flux, True)
    for source in ("lfc", "hcl"):
        if source in used_sources:
            line_wave, line_flux = _get_line_list(
                source,
                spectrograph,
                wl_min.to_value(u.micron),
                wl_max.to_value(u.micron),
            )
            spectra[source] = (line_wave, line_flux, False)

    # ---------------- Render each science and sky fiber ----------------
    rate = 0.0
    peak_rate = 0.0
    spectrum_rate = None
    if return_spectrum_rate:
        spectrum_rate = []
    for fiber, sources in fiber_sources.items():
        if sources[0] not in ("science", "sky"):
            continue
        fiber_rate = 0.0
        for source in sources:
            source_wave, source_flux, continuous = spectra[source]
            fiber_rate = fiber_rate + _render_fiber(
                spectrograph,
                orders,
                fiber,
                source_wave,
                source_flux,
                continuous,
                include_blaze,
                wavesol_model,
            )
        if sources[0] == "science":
            peak_rate = max(peak_rate, np.max(fiber_rate))
            if return_spectrum_rate:
                spectrum_rate.append(_sum_trace_boxes(fiber_rate, spectrograph, fiber, orders))
        rate = rate + fiber_rate
    if return_spectrum_rate:
        spectrum_rate = np.array(spectrum_rate)

    # ---------------- Render the calibration sources ----------------
    cal_rates = []
    for fiber, sources in fiber_sources.items():
        if sources[0] in ("etalon", "lfc", "hcl"):
            source_wave, source_flux, continuous = spectra[sources[0]]
            cal_rate = _render_fiber(
                spectrograph,
                orders,
                fiber,
                source_wave,
                source_flux,
                continuous,
                include_blaze,
                wavesol_model,
            )
            cal_rates.append(cal_rate)
    # Each is scaled so its brightest pixel equals the brightest pixel of the science fibers (with
    # their sky), or without a science fiber, the brightest pixel of the brightest one.
    if len(science_fibers) > 0:
        cal_peak = peak_rate
    elif len(cal_rates) > 0:
        cal_peak = max(cal_rate.max() for cal_rate in cal_rates)
    for cal_rate in cal_rates:
        rate = rate + cal_rate * (cal_peak / cal_rate.max())
    if len(science_fibers) == 0:
        peak_rate = np.max(rate)

    object_fibers = _get_object_fiber_labels(fiber_sources, spectrograph)
    return rate, peak_rate, object_fibers, spectrum_rate


def _get_wavelength_range(spectrograph: str, orders: list[int]) -> tuple[Quantity, Quantity]:
    """
    Returns the shortest and longest wavelengths that fall on the detector in the given orders.

    The range covers all three fibers of the HDF model's wavelength solution and is padded by 0.5%
    on each side.
    """
    wavesol = get_zemax_wavelength_solution(spectrograph)
    waves = np.concatenate(
        [wavesol[fiber][order]["wavelength"] for fiber in wavesol for order in orders],
    )
    return 0.995 * waves.min() * u.micron, 1.005 * waves.max() * u.micron


def _make_wavelength_grid(wl_min: Quantity, wl_max: Quantity, resolution: float) -> Quantity:
    """Returns a wavelength grid from wl_min to wl_max with a constant resolving power, in microns."""
    log_wave = np.arange(
        np.log(wl_min.to_value(u.micron)),
        np.log(wl_max.to_value(u.micron)),
        1.0 / resolution,
    )
    return np.exp(log_wave) * u.micron


def _make_etalon_spectrum(
    spectrograph: str,
    wl_min: Quantity,
    wl_max: Quantity,
) -> tuple[Quantity, Quantity]:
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
    continuous: bool,
    blaze: bool,
    wavesol: datamodels.CalibrationModel | None,
) -> np.ndarray:
    """
    Renders one spectrum in one fiber onto the detector and returns the rate map in photons/s per
    pixel.

    A continuous spectrum is a flux density, which is multiplied by the telescope area. Otherwise
    ``wave`` and ``flux`` are a line list with a rate per line (ph/s or erg/s), with no telescope
    area. It is rendered with :meth:`SimulateRateMap.create_native_rate_map` in the given orders,
    with the light placed by the wavelength solution ``wavesol``, or by the HDF model if it is None.
    """
    srm = SimulateRateMap(spectrograph)
    srm.set_fiber_spectrum(wave, flux, fiber=fiber, continuous=continuous)
    return srm.create_native_rate_map(apply_blaze=blaze, wavesol=wavesol, orders=orders)


def _sum_trace_boxes(
    fiber_rate: np.ndarray,
    spectrograph: str,
    fiber: int,
    orders: list[int],
) -> np.ndarray:
    """
    Returns the 1D spectrum of each order of one fiber: the fiber's rate map summed in each
    detector row over a box of ``_SPECTRUM_BOX_WIDTH`` pixels centred on the order's Zemax trace,
    with shape (Norders, Nrows).

    ``fiber_rate`` holds only this fiber, so the box gets no light from the other fibers, and the
    neighbouring orders of the fiber are too far away to reach it. The tiny negative rates of the
    PSF interpolation are clipped first, as in :func:`simulate_L0`. The trace comes from
    :func:`~hispecdrp.simulations.simulate_rate_map.get_zemax_trace_positions`, in the HDF image's
    columns x and rows y. ``SimulateRateMap.create_native_rate_map`` flips the columns of that
    square image and turns it a quarter turn clockwise, so in the rate map the trace at HDF column
    x is in row Npix - 1 - x and column Npix - 1 - y.
    """
    fiber_rate = np.clip(fiber_rate, 0.0, None)
    traces = get_zemax_trace_positions(spectrograph)[fiber]
    spectrum_rate = []
    for order in orders:
        y = traces[order]["y"]
        Npix = len(y)
        # The trace column in each rate-map row, from the first row to the last
        center = (Npix - 1 - y)[::-1]
        first_col = np.round(center - (_SPECTRUM_BOX_WIDTH - 1) / 2).astype(int)
        cols = first_col[:, None] + np.arange(_SPECTRUM_BOX_WIDTH)
        box = np.take_along_axis(fiber_rate, cols, axis=1)
        spectrum_rate.append(np.sum(box, axis=1))
    return np.array(spectrum_rate)
