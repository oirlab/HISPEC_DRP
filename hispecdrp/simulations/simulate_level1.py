"""
This module simulates L1 spectra directly in 1D, without simulating the detector or running the pipelines.

:func:`simulate_L1` puts the star in fiber 1, optionally the sky in fiber 2 (and added to fiber 1)
and a simultaneous etalon in fiber 3, like :func:`~hispecdrp.simulations.simulate_level0.simulate_L0`.
Each spectrum is multiplied by the throughput and the sinc² blaze, convolved with an effective LSF
and sampled on the pixels of a wavelength solution. The wavelength solution and the LSF come from
a calibration DB, so the convolution with the effective LSF stands in for spectral extraction.
"""

from __future__ import annotations

import datetime
import logging
import os
from typing import Any

import astropy.units as u
import numpy as np
from astropy.table import Table

from .. import datamodels
from ..datamodels import hispec_config
from ..datamodels.dqflags import DQ_FLAGS
from ..primitives.utils.sky import get_sky_spectrum
from ..primitives.utils.spectral_utils import doppler_shift_wave
from ..utils.photometry import resolve_twomass_mag_ab, scale_to_2mass_mag
from .etalon import make_etalon_transmission
from .lsf import convolve_epsf_lsf, make_epsf_fine_grid, make_zemax_epsf_lsfs
from .simulate_rate_map import get_zemax_hdf_data
from .throughput import blaze_efficiency_sinc, get_total_throughput
from .utils import (
    _FLUX_UNIT,
    _get_etalon_params,
    _get_sim_berv,
    _get_telescope_primary_diameter,
    _load_template,
    _make_sim_meta,
)

logger = logging.getLogger(__name__)

__all__ = ["simulate_L1"]

# Fine uniform wavelength grid for the LSF convolution: samples per detector pixel
# (at the order's smallest dispersion), and padding beyond each end of the order in pixels.
_FINE_SAMPLES_PER_PIXEL = 8
_FINE_PAD_PIXELS = 20

# Cal types selected for wavesol='lfc' and wavesol='zemax'.
_WAVESOL_CAL_TYPES = {"lfc": "lfc_wavesol", "zemax": "zemax_wavesol"}


def simulate_L1(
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
    lsf: Any = None,
    blaze: bool = True,
    throughput: bool = True,
    sky_fiber: bool = False,
    etalon_fiber: bool = False,
    tellurics: bool = False,
    seed: int | None = None,
) -> tuple[datamodels.L1Model, dict[str, datamodels.CalibrationModel]]:
    """
    Simulates an L1 spectrum of a star directly in 1D and returns it with the calibrations it used.

    The star is scaled to the given 2MASS magnitude, Doppler shifted and put in fiber 1. With
    ``sky_fiber``, the sky is added to fiber 1 and is also put alone in fiber 2. With
    ``etalon_fiber``, the etalon's Airy transmission is put in fiber 3 and scaled so its brightest
    pixel equals the brightest pixel of fiber 1. For each fiber and order, the spectrum is converted
    to a photon rate with the telescope area, multiplied by the throughput (not for the etalon) and
    the blaze, convolved with the LSF on a fine uniform grid, and sampled at the pixel centres of
    the wavelength solution times the pixel width, which gives e-/s per pixel.

    The magnitude always sets the flux. Noise is added only when ``max_snr`` is given: the exposure
    time is then chosen so the brightest pixel of fiber 1 has a Poisson SNR of ``max_snr``, and
    Poisson noise for that exposure time is added to all fibers. Without ``max_snr`` the spectrum is
    noiseless, its errors are 0, and ``exposure_time`` (0 if unset) only goes in the metadata.

    The star is Doppler shifted by ``vel_star`` and by the exposure's barycentric velocity (BERV),
    which is written to ``meta.target_barycentric_velocity`` and the ``BARYCORR`` tables so Stage 2
    uses the same value. The BERV is chosen as in
    :func:`~hispecdrp.simulations.simulate_level0.simulate_L0`.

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
        The echelle orders to simulate, in any order and not necessarily adjacent. The L1 always
        has a row for every order of the spectrograph; the other orders are NaN and flagged
        DO_NOT_USE. If None, all orders are simulated.
    meta : dict or None
        Metadata of the exposure, as for ``simulate_L0``.
    exposure_time : float or None
        The exposure time in seconds of a noiseless spectrum. If None, 0 is used. It can't be
        combined with ``max_snr``.
    max_snr : float or None
        The Poisson SNR of the brightest fiber 1 pixel. If given, the exposure time is set from it
        and Poisson noise is added. It can't be combined with ``exposure_time``.
    wavesol : str or CalibrationModel
        The wavelength solution. 'lfc' selects the ``lfc_wavesol`` from the calibration DB and
        'zemax' selects the ``zemax_wavesol``. A cal ID, a path or a calibration model is used as
        given.
    lsf : float, str, GaussianLSFModel, False or None
        The effective LSF. None selects the LSF from the calibration DB. A cal ID, a path or a
        GaussianLSFModel is used as given. A float is a resolving power R and gives a Gaussian
        with FWHM = λ / R. 'zemax_epsf' uses the Zemax effective PSFs of the rate map summed over
        all their rows (see :func:`~hispecdrp.simulations.lsf.make_zemax_epsf_lsfs`): the spectrum
        is put on a grid with one sample per Zemax PSF sample (10 per pixel for BSPEC), aligned
        with the pixel centres, and each sample's light is spread over the pixels with that LSF. False skips the convolution.
    blaze : bool
        Whether to apply the sinc² blaze of the HDF model.
    throughput : bool
        Whether to apply the telescope and instrument throughput to the star and the sky.
    sky_fiber : bool
        Whether to add the sky to fiber 1 and put it alone in fiber 2.
    etalon_fiber : bool
        Whether to put a simultaneous etalon in fiber 3.
    tellurics : bool
        Whether to apply telluric absorption. This is not implemented yet.
    seed : int or None
        The seed of the random number generator for the noise.

    Returns
    -------
    l1 : L1Model
        The simulated spectra in e-/s per pixel. For each simulated fiber it holds the spectra,
        their errors and DQ, the wavelengths, the mid-exposure times and a ``BARYCORR`` table.
    cals : dict
        The calibrations that were used: ``'wavesol'``, ``'lsf'`` (when the LSF is a calibration
        model) and ``'fiberflat'``. The fiberflat's spectrum is the blaze × throughput applied to
        each fiber, so Stage 2 blaze correction with it removes exactly what was applied.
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
    fibers = [1]
    if sky_fiber:
        fibers.append(2)
    if etalon_fiber:
        fibers.append(3)

    # ---------------- Metadata, BERV and output model ----------------
    meta = _make_sim_meta(spectrograph, meta)
    mjd_start = meta["mjd_start"]
    berv = _get_sim_berv(meta, mjd_start + (exposure_time or 0.0) / 2 / 86400)
    meta["target_barycentric_velocity"] = berv
    meta["noiseless"] = max_snr is None
    meta["object_fiber1"] = "SCIENCE"
    meta["object_fiber2"] = "SKY" if sky_fiber else "BLOCKED"
    meta["object_fiber3"] = f"ETALON-{spectrograph[0]}" if etalon_fiber else "BLOCKED"
    l1 = datamodels.L1Model(meta=meta)

    # ---------------- Calibrations ----------------
    wavesol_model = _get_wavesol(wavesol, l1)
    use_zemax_epsf = isinstance(lsf, str) and lsf == "zemax_epsf"
    if lsf is None:
        from ..calibrations import LSFSelector
        lsf_model = _select_calibration(l1, LSFSelector())
    elif lsf is False or isinstance(lsf, (int, float)) or use_zemax_epsf:
        lsf_model = None
    else:
        lsf_model = _get_calibration(lsf, l1)

    # One row per order of the spectrograph, in the L1's order.
    wave = {}
    for fiber in fibers:
        cal_wave = getattr(wavesol_model, f"wave_fib{fiber}")
        wave[fiber] = np.stack([cal_wave[wavesol_model.order_index(order)] for order in all_orders])

    # ---------------- Input spectra (erg/s/cm²/Å, wavelength in microns) ----------------
    star_wave, star_flux = _load_template(template)
    star_flux = scale_to_2mass_mag(star_wave, star_flux, mag_ab=mag_ab, filter_band=filter_band)
    star = (
        doppler_shift_wave(star_wave, vel_star, berv).to_value(u.micron),
        star_flux.to_value(_FLUX_UNIT),
    )
    sky = None
    if sky_fiber:
        sky_wave, sky_flux = get_sky_spectrum()
        sky = (sky_wave.to_value(u.micron), sky_flux.to_value(_FLUX_UNIT))

    # ---------------- Simulate e-/s per pixel ----------------
    area = np.pi * (_get_telescope_primary_diameter() / 2.0) ** 2
    blaze_params = _get_blaze_parameters(spectrograph)
    fsr, finesse = _get_etalon_params(spectrograph)
    if use_zemax_epsf:
        zemax_data = get_zemax_hdf_data(spectrograph)
    rate = {}
    fiberflat_spec = {}
    for fiber in fibers:
        rate[fiber] = np.full(wave[fiber].shape, np.nan)
        fiberflat_spec[fiber] = np.ones(wave[fiber].shape)
        for order in orders:
            i = all_orders.index(order)
            w_pix = wave[fiber][i]
            if use_zemax_epsf:
                psf_wavelengths, epsf_lsfs, oversample = make_zemax_epsf_lsfs(zemax_data, fiber, order)
                x_fine, w_fine = make_epsf_fine_grid(w_pix, oversample, epsf_lsfs.shape[1])
            else:
                w_fine = _make_fine_grid(w_pix)

            # Flux density and applied response on the fine grid and at the pixels.
            if fiber == 3:
                flux = make_etalon_transmission(w_fine, fsr, finesse)
            else:
                flux = np.interp(w_fine, star[0], star[1], left=0.0, right=0.0) if fiber == 1 else np.zeros_like(w_fine)
                if sky is not None:
                    flux = flux + np.interp(w_fine, sky[0], sky[1], left=0.0, right=0.0)
            response_fine = np.ones_like(w_fine)
            response_pix = np.ones_like(w_pix)
            if throughput and fiber != 3:
                response_fine = response_fine * get_total_throughput(w_fine * u.micron)
                response_pix = response_pix * get_total_throughput(w_pix * u.micron)
            if blaze:
                response_fine = response_fine * _get_blaze(blaze_params, order, w_fine)
                response_pix = response_pix * _get_blaze(blaze_params, order, w_pix)

            # Photon rate density (ph/s/µm) times the response, convolved with the LSF.
            density = (flux * _FLUX_UNIT * area).to_value(
                u.ph / u.s / u.micron, equivalencies=u.spectral_density(w_fine * u.micron)
            ) * response_fine
            if use_zemax_epsf:
                # Spread over the pixels with the Zemax effective LSF (e-/s per pixel).
                rate[fiber][i] = convolve_epsf_lsf(
                    x_fine, w_fine, density, psf_wavelengths, epsf_lsfs, oversample, w_pix.size
                )
            else:
                if lsf_model is not None:
                    density = lsf_model.convolve_spectrum(w_fine, density, fiber=fiber, order=order)
                elif lsf is not False:
                    density = _convolve_gaussian(w_fine, density, w_fine / float(lsf))
                # Sample at the pixel centres times the pixel width in wavelength (e-/s per pixel).
                rate[fiber][i] = np.interp(w_pix, w_fine, density) * np.abs(np.gradient(w_pix))
            fiberflat_spec[fiber][i] = response_pix

    if etalon_fiber:
        rate[3] = rate[3] * (np.nanmax(rate[1]) / np.nanmax(rate[3]))

    # ---------------- Noise ----------------
    if max_snr is None:
        if exposure_time is None:
            exposure_time = 0.0
    else:
        exposure_time = float(max_snr) ** 2 / np.nanmax(rate[1])
        logger.info("max_snr=%.1f gives exposure_time=%.4g s.", max_snr, exposure_time)
    rng = np.random.default_rng(seed)
    mid_time = mjd_start + exposure_time / 2 / 86400
    l1.meta.exposure_time = float(exposure_time)
    for fiber in fibers:
        r = rate[fiber]
        if max_snr is None:
            spec = r
            var_poisson = np.zeros_like(r)
            spec_err = np.zeros_like(r)
        else:
            expected = np.clip(np.nan_to_num(r, nan=0.0), 0.0, None)
            spec = np.where(np.isfinite(r), rng.poisson(expected * exposure_time) / exposure_time, np.nan)
            var_poisson = expected / exposure_time
            spec_err = np.sqrt(var_poisson)
        dq = np.where(np.isfinite(spec), 0, DQ_FLAGS["DO_NOT_USE"]).astype(np.uint32)
        setattr(l1, f"spec_uncal_fib{fiber}", spec.astype(np.float32))
        setattr(l1, f"spec_uncal_err_fib{fiber}", spec_err.astype(np.float32))
        setattr(l1, f"spec_uncal_var_poisson_fib{fiber}", var_poisson.astype(np.float32))
        setattr(l1, f"spec_uncal_var_rnoise_fib{fiber}", np.zeros(r.shape, dtype=np.float32))
        setattr(l1, f"spec_uncal_dq_fib{fiber}", dq)
        setattr(l1, f"wave_fib{fiber}", wave[fiber].copy())
        setattr(l1, f"mid_time_fib{fiber}", np.full(r.shape, mid_time))
        setattr(l1, f"barycorr_fib{fiber}", Table({"MJDUTC": [mid_time], "MBJD": [mid_time], "BERV": [berv]}))

    # ---------------- Calibrations used ----------------
    cals = {"wavesol": wavesol_model}
    if lsf_model is not None:
        cals["lsf"] = lsf_model
    for role, cal_model in cals.items():
        _add_calibration_row(l1, cal_model, role)
    cals["fiberflat"] = _make_fiberflat(l1, wave, fiberflat_spec)
    return l1, cals


# =============================================================================
# Calibrations
# =============================================================================

def _select_calibration(l1, selector) -> datamodels.CalibrationModel:
    """Selects a calibration for the L1 from the calibration DB with the given selector and returns it opened."""
    from ..calibrations import HISPECCalibrationStore

    with HISPECCalibrationStore(instrument_name=l1.meta.instrument_name) as store:
        path, record = store.select_and_get_calibration(l1, selector)
    logger.info("Selected %s from the calibration DB.", record.get("filename"))
    return datamodels.open(path)


def _get_calibration(value, l1) -> datamodels.CalibrationModel:
    """Returns a calibration model given as a model, a cal ID or a path."""
    from koa_middleware.utils import is_valid_uuid

    from ..calibrations import HISPECCalibrationStore

    if isinstance(value, datamodels.CalibrationModel):
        return value
    if isinstance(value, (str, os.PathLike)) and is_valid_uuid(str(value)):
        with HISPECCalibrationStore(instrument_name=l1.meta.instrument_name) as store:
            path, _ = store.get_calibration(str(value))
        return datamodels.open(path)
    if isinstance(value, (str, os.PathLike)):
        return datamodels.open(str(value))
    raise TypeError(f"Unsupported calibration of type {type(value).__name__}.")


def _get_wavesol(value, l1) -> datamodels.CalibrationModel:
    """
    Returns the wavelength solution: the DB's ``lfc_wavesol`` for 'lfc', its ``zemax_wavesol`` for
    'zemax', or the given cal ID, path or model.
    """
    from ..calibrations import WavelengthSolutionSelector

    if isinstance(value, str) and value in _WAVESOL_CAL_TYPES:
        selector = WavelengthSolutionSelector(cal_type=_WAVESOL_CAL_TYPES[value], fallback_cal_types=[])
        return _select_calibration(l1, selector)
    return _get_calibration(value, l1)


def _add_calibration_row(model, cal_model, role: str) -> None:
    """Adds a row for ``cal_model`` to the model's calibrations table, with the same columns primitives write."""
    import hispecdrp

    meta = cal_model.meta
    model.calibrations.add_row({
        "CAL_ROLE": role,
        "FILENAME": meta.filename or "None",
        "TIME_APPLIED": datetime.datetime.now().isoformat(timespec="microseconds"),
        "CAL_TYPE": meta.cal_type,
        "DATETIME_OBS": meta.datetime_obs or "None",
        "LAST_PROCESSED": meta.last_processed or None,
        "ID": meta.cal_id,
        "CLASS": "simulate_L1",
        "DRP_VERSION": meta.drp_version or hispecdrp._version.__version__,
    })


def _make_fiberflat(l1, wave, fiberflat_spec) -> datamodels.FiberflatModel:
    """
    Returns a FiberflatModel whose spectrum is the blaze × throughput applied to each fiber.

    Stage 2 blaze correction divides by this spectrum, so it removes exactly what was applied.
    """
    fiberflat = datamodels.FiberflatModel(meta={
        "spectrograph": l1.meta.spectrograph,
        "instrument_name": l1.meta.instrument_name,
        "order_start": l1.meta.order_start,
        "order_end": l1.meta.order_end,
        "mjd_start": l1.meta.mjd_start,
    })
    for fiber, spec in fiberflat_spec.items():
        setattr(fiberflat, f"spec_fib{fiber}", spec.astype(np.float32))
        setattr(fiberflat, f"spec_err_fib{fiber}", np.zeros(spec.shape, dtype=np.float32))
        setattr(fiberflat, f"spec_dq_fib{fiber}", np.zeros(spec.shape, dtype=np.uint32))
        setattr(fiberflat, f"wave_fib{fiber}", wave[fiber].copy())
    return fiberflat


# =============================================================================
# Instrument response and LSF
# =============================================================================

def _get_blaze_parameters(spectrograph: str) -> tuple[u.Quantity, u.Quantity]:
    """
    Returns the blaze angle and groove spacing from the HDF instrument model.

    They are converted the same way the rate map simulator converts them.
    """
    zemax_data = get_zemax_hdf_data(spectrograph)
    blaze_angle = abs(float(zemax_data["blaze_angle"])) * u.deg
    # The HDF 'groove_spacing' is a groove density (per mm); the rate map passes its inverse.
    groove_spacing = 1.0 / (float(zemax_data["groove_spacing"]) / u.mm)
    return blaze_angle, groove_spacing


def _get_blaze(blaze_params, order: int, wave: np.ndarray) -> np.ndarray:
    """Returns the sinc² blaze efficiency of one order at the given wavelengths in microns."""
    blaze_angle, groove_spacing = blaze_params
    efficiency = np.asarray(blaze_efficiency_sinc(blaze_angle, order, groove_spacing, wave * u.micron))
    return np.nan_to_num(efficiency, nan=0.0)


def _make_fine_grid(wave_pix: np.ndarray) -> np.ndarray:
    """
    Returns a uniform wavelength grid in microns for the LSF convolution of one order.

    The grid covers the order plus some padding at each end, and its step is smaller than the
    order's smallest pixel width.
    """
    dispersion = np.abs(np.gradient(wave_pix))
    step = float(np.min(dispersion)) / _FINE_SAMPLES_PER_PIXEL
    pad = _FINE_PAD_PIXELS * float(np.max(dispersion))
    lo, hi = float(np.min(wave_pix)) - pad, float(np.max(wave_pix)) + pad
    return lo + step * np.arange(int(np.ceil((hi - lo) / step)) + 1)


def _convolve_gaussian(wave: np.ndarray, spec: np.ndarray, fwhm: np.ndarray) -> np.ndarray:
    """
    Convolves a spectrum with a Gaussian whose width changes along the spectrum, and returns it.

    ``wave`` must be a uniform grid. ``fwhm`` gives the Gaussian FWHM at each sample, in the same
    units as ``wave``.
    """
    from ..datamodels.gausslsf import _make_gaussians_chromatic, _make_kernel_grid
    from ..primitives.lsf.lsf_convolve import convolve_numba_1d_chromatic

    step = float(wave[1] - wave[0])
    kernel_grid = _make_kernel_grid(step, fwhm, 5.0)
    kernels = _make_gaussians_chromatic(kernel_grid, fwhm)
    return convolve_numba_1d_chromatic(spec, kernels)
