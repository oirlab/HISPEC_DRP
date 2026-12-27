"""
This module simulates L1 spectra directly in 1D, without simulating the detector or running the pipelines.

:func:`simulate_L1` puts any of the star, the sky, an etalon, the LFC and the hollow cathode lamp
(HCL) in any fiber, like :func:`~hispecdrp.simulations.simulate_level0.simulate_L0`.
Each spectrum is multiplied by the throughput and the sinc² blaze, convolved with an effective LSF
and sampled on the pixels of a wavelength solution. The wavelength solution and the LSF come from
a calibration DB, so the convolution with the effective LSF stands in for spectral extraction.
"""

import datetime
import logging
import os
from typing import Any

from astropy.table import Table
import astropy.units as u
import numpy as np

from .. import datamodels
from ..datamodels import hispec_config
from ..datamodels.dqflags import DQ_FLAGS
from ..primitives.telluric_correction.telluric_models import get_telluric_transmission
from ..primitives.utils.convolve import convolve_numba_1d_chromatic, make_fine_uniform_grid
from ..primitives.utils.cubic_spline import cubic_spline_build, cubic_spline_eval
from ..primitives.utils.spectral_utils import doppler_shift_wave
from ..utils.photometry import resolve_twomass_mag_ab, scale_to_2mass_mag
from ..utils.sky import get_sky_spectrum
from .etalon import make_etalon_transmission
from .lsf import _convolve_epsf_lsf, _make_epsf_fine_grid, _make_zemax_epsf_lsfs, make_zemax_elsf
from .simulate_rate_map import _line_flux_to_photon_rate, get_zemax_hdf_data
from .throughput import blaze_efficiency_sinc, get_total_throughput
from .utils import (
    _FLUX_UNIT,
    _get_etalon_params,
    _get_fiber_sources,
    _get_line_list,
    _get_object_fiber_labels,
    _get_sim_berv,
    _get_telescope_primary_diameter,
    _load_template,
    _make_sim_meta,
)


logger = logging.getLogger(__name__)

__all__ = ["simulate_L1"]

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
    lsf: Any = "zemax",
    blaze: bool = True,
    throughput: bool = True,
    fibers: dict | None = None,
    drift_etalon: float = 0.0,
    tellurics: bool = False,
    flux_density: bool = False,
    seed: int | None = None,
) -> tuple[datamodels.L1Model, dict[str, datamodels.CalibrationModel]]:
    """
    Simulates an L1 spectrum directly in 1D, with the star, the sky, an etalon, the LFC or the
    hollow cathode lamp (HCL) in each fiber, and returns it with the calibrations it used.

    ``fibers`` says which sources go in which fiber, and the sources of one fiber are added
    together. The star is scaled to the given 2MASS magnitude and Doppler shifted. The sky is the
    sky emission spectrum. The etalon is its Airy transmission with a peak of 1 erg/s/cm²/Å,
    Doppler shifted by ``drift_etalon``. The LFC and the HCL are unresolved lines with the rates
    of :func:`~hispecdrp.simulations.simulate_cals.make_lfc_L0` and
    :func:`~hispecdrp.simulations.simulate_cals.make_hcl_L0`: 1 erg/s per LFC mode, and the
    relative photon flux of each HCL line in ph/s.

    For each fiber, order and source, the star, the sky and the etalon are converted to a photon
    rate density with the telescope area, and each LFC or HCL line's rate is split between the two
    samples of the fine grid around its wavelength. The star and the sky are multiplied by the
    throughput, and every source by the blaze. The result is convolved with the LSF on the fine
    grid and sampled at the pixel centres of the wavelength solution times the pixel width, which
    gives e-/s per pixel. When a fiber holds the star, each etalon, LFC and HCL source is then
    scaled so its brightest pixel equals the brightest pixel of the fibers that hold the star.

    The magnitude always sets the flux. Noise is added only when ``max_snr`` is given: the exposure
    time is then chosen so the brightest pixel of the fibers that hold the star (of all fibers
    without a star) has a Poisson SNR of ``max_snr``, and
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
    template : dict, tuple or None
        The stellar template. A tuple is ``(wavelength, flux)`` as astropy Quantities, with the flux
        a flux density. A dict holds PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_template`. It is required when a
        fiber holds the star, and only then.
    mag_ab, mag_vega : float or None
        The 2MASS magnitude of the star, in AB or Vega. One of them is required with a template.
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
        The Poisson SNR of the brightest pixel of the fibers that hold the star, or of all fibers
        without a star. If given, the exposure time is set from it
        and Poisson noise is added. It can't be combined with ``exposure_time``.
    wavesol : str or CalibrationModel
        The wavelength solution. 'lfc' selects the ``lfc_wavesol`` from the calibration DB and
        'zemax' selects the ``zemax_wavesol``. A cal ID, a path or a calibration model is used as
        given.
    lsf : float, str, GaussianLSFModel or False
        The effective LSF. A cal ID, a path or a GaussianLSFModel is used as given. A float is a
        resolving power R and gives a Gaussian with FWHM = λ / R. 'zemax' and 'zemax_elsf' use the
        Zemax effective PSFs of the rate map, summed over all their rows and linearly interpolated
        in wavelength. With 'zemax', the spectrum is put on a grid with one sample per Zemax PSF
        sample (10 per pixel for BSPEC), aligned with the pixel centres, and each sample's light is
        spread over the pixels with its LSF. With 'zemax_elsf', the spectrum is convolved on the
        same uniform grid as the other LSFs with the LSFs of
        :func:`~hispecdrp.simulations.lsf.make_zemax_elsf` and sampled at the pixel centres. False
        skips the convolution.
    blaze : bool
        Whether to apply the sinc² blaze of the HDF model.
    throughput : bool
        Whether to apply the telescope and instrument throughput to the star and the sky.
    fibers : dict or None
        The sources of each fiber: a fiber number maps to one source or a list of sources, each
        'star', 'sky', 'etalon', 'lfc' or 'hcl'. For example ``{1: ['star', 'sky'], 2: 'sky',
        3: 'etalon'}`` puts the star and the sky in fiber 1, the sky alone in fiber 2 and an etalon
        in fiber 3, and ``{2: 'lfc'}`` puts the LFC alone in fiber 2. The fibers left out are
        not simulated. If None, the star is put alone in fiber 1. Each fiber's ``object_fiber``
        label is 'SCIENCE' if it holds the star, else the label of its first source.
    drift_etalon : float
        The drift of the etalon in m/s. Its lines are Doppler shifted by this velocity.
    tellurics : bool
        Whether to multiply the star by the telluric transmission of
        :func:`~hispecdrp.primitives.telluric_correction.telluric_models.get_telluric_transmission`
        at the mean of ``meta['airmass_start']`` and ``meta['airmass_end']``, which are then
        required. The sky is not multiplied by it.
    flux_density : bool
        Whether to divide each fiber's spectrum by its pixel width in microns (the absolute
        gradient of its wavelengths along the order), which gives e-/s/µm in place of e-/s per
        pixel. The errors are divided by the same width and the variances by its square.
    seed : int or None
        The seed of the random number generator for the noise.

    Returns
    -------
    l1 : L1Model
        The simulated spectra in e-/s per pixel, or in e-/s/µm with ``flux_density``. For each
        simulated fiber it holds the spectra, their errors and DQ, the wavelengths, the
        mid-exposure times and a ``BARYCORR`` table.
    cals : dict
        The calibrations that were used: ``'wavesol'``, ``'lsf'`` (when the LSF is a calibration
        model) and ``'fiberflat'``. The fiberflat's spectrum is the blaze of each fiber, times the
        throughput in a fiber that holds the star or the sky, so Stage 2 blaze correction with it
        removes exactly what was applied.
    """
    spectrograph = spectrograph.upper()

    # ---------------- Validate options ----------------
    fiber_sources = _get_fiber_sources(fibers)
    star_fibers = [fiber for fiber, sources in fiber_sources.items() if "star" in sources]
    if len(star_fibers) > 0 and template is None:
        raise ValueError(f"Fibers {star_fibers} hold the star, so give a stellar template.")
    if len(star_fibers) == 0 and template is not None:
        raise ValueError("A stellar template is given, but no fiber holds the star.")
    if exposure_time is not None and max_snr is not None:
        raise ValueError("Set exposure_time or max_snr, not both.")
    if exposure_time is not None and exposure_time <= 0:
        raise ValueError(f"exposure_time must be positive, got {exposure_time}.")
    if max_snr is not None and max_snr <= 0:
        raise ValueError(f"max_snr must be positive, got {max_snr}.")
    if template is not None:
        mag_ab, filter_band = resolve_twomass_mag_ab(
            mag_ab=mag_ab,
            mag_vega=mag_vega,
            filter_band=filter_band,
        )
        if mag_ab is None:
            raise ValueError("Give the star's magnitude with mag_ab or mag_vega, and filter_band.")

    all_orders = hispec_config.HISPECConfig.get_order_list(spectrograph)
    if orders is None:
        orders = all_orders
    unknown_orders = sorted(set(orders) - set(all_orders))
    if unknown_orders:
        raise ValueError(
            f"Orders {unknown_orders} are not {spectrograph} orders ({all_orders[0]} to {all_orders[-1]}).",
        )
    used_sources = set()
    for sources in fiber_sources.values():
        used_sources.update(sources)

    # ---------------- Metadata, BERV and output model ----------------
    meta = _make_sim_meta(spectrograph, meta)
    mjd_start = meta["mjd_start"]
    berv = _get_sim_berv(meta, mjd_start + (exposure_time or 0.0) / 2 / 86400)
    meta["target_barycentric_velocity"] = berv
    meta["noiseless"] = max_snr is None
    object_fibers = _get_object_fiber_labels(fiber_sources, spectrograph)
    for fiber, label in object_fibers.items():
        meta[f"object_fiber{fiber}"] = label
    l1 = datamodels.L1Model(meta=meta)

    # ---------------- Calibrations ----------------
    wavesol_model = _get_wavesol(wavesol, l1)
    use_zemax_epsf = isinstance(lsf, str) and lsf == "zemax"
    use_zemax_elsf = isinstance(lsf, str) and lsf == "zemax_elsf"
    if lsf is False or isinstance(lsf, (int, float)) or use_zemax_epsf or use_zemax_elsf:
        lsf_model = None
    else:
        lsf_model = _get_calibration(lsf, l1)

    # One row per order of the spectrograph, in the L1's order.
    wave = {}
    for fiber in fiber_sources:
        cal_wave = getattr(wavesol_model, f"wave_fib{fiber}")
        wave[fiber] = np.stack([cal_wave[wavesol_model.order_index(order)] for order in all_orders])

    # ---------------- Input spectra (erg/s/cm²/Å, wavelength in microns) ----------------
    star = None
    if "star" in used_sources:
        star_wave, star_flux = _load_template(template)
        star_flux = scale_to_2mass_mag(star_wave, star_flux, mag_ab=mag_ab, filter_band=filter_band)
        star = (
            doppler_shift_wave(star_wave, vel_star, berv).to_value(u.micron),
            star_flux.to_value(_FLUX_UNIT),
        )
    sky = None
    if "sky" in used_sources:
        sky_wave, sky_flux = get_sky_spectrum(resolution=3e5)
        sky = (sky_wave.to_value(u.micron), sky_flux.to_value(_FLUX_UNIT))
    telluric = None
    if tellurics:
        airmass = np.mean([meta["airmass_start"], meta["airmass_end"]])
        telluric = get_telluric_transmission(airmass)
    # The LFC and HCL lines (wavelength in microns, ph/s per line) over all simulated fibers and
    # orders, padded by 1% for the fine grids that reach past the ends of the orders.
    lines = {}
    wave_min = 0.99 * min(np.nanmin(wave[fiber]) for fiber in fiber_sources)
    wave_max = 1.01 * max(np.nanmax(wave[fiber]) for fiber in fiber_sources)
    for source in ("lfc", "hcl"):
        if source in used_sources:
            line_wave, line_flux = _get_line_list(source, spectrograph, wave_min, wave_max)
            line_rate = _line_flux_to_photon_rate(line_flux, line_wave)
            lines[source] = (line_wave.to_value(u.micron), line_rate.to_value(u.ph / u.s))

    # ---------------- Simulate e-/s per pixel, per fiber and source ----------------
    area = np.pi * (_get_telescope_primary_diameter() / 2.0) ** 2
    blaze_params = _get_blaze_parameters(spectrograph)
    fsr, finesse = _get_etalon_params(spectrograph)
    if use_zemax_epsf:
        zemax_data = get_zemax_hdf_data(spectrograph)
    source_rate = {}
    fiberflat_spec = {}
    for fiber, sources in fiber_sources.items():
        source_rate[fiber] = {}
        for source in sources:
            source_rate[fiber][source] = np.full(wave[fiber].shape, np.nan)
        fiberflat_spec[fiber] = np.ones(wave[fiber].shape)
        # The throughput goes in the fiberflat of a fiber that holds the star or the sky.
        fiber_throughput = throughput and ("star" in sources or "sky" in sources)
        for order in orders:
            i = all_orders.index(order)
            w_pix = wave[fiber][i]
            if use_zemax_epsf:
                psf_wavelengths, epsf_lsfs, oversample = _make_zemax_epsf_lsfs(
                    zemax_data,
                    fiber,
                    order,
                )
                x_fine, w_fine = _make_epsf_fine_grid(w_pix, oversample, epsf_lsfs.shape[1])
            else:
                w_fine = make_fine_uniform_grid(w_pix)
            if use_zemax_elsf:
                # Row i of make_zemax_elsf is the light of a line at w_fine[i] landing at each
                # offset; the convolution gathers the light at w_fine[i], so it takes the reverse.
                _, elsfs = make_zemax_elsf(fiber, order, wave=w_fine, spectrograph=spectrograph)
                elsfs = elsfs[:, ::-1]

            # Response applied on the fine grid and at the pixels.
            blaze_fine = np.ones_like(w_fine)
            response_pix = np.ones_like(w_pix)
            if blaze:
                blaze_fine = _get_blaze(blaze_params, order, w_fine)
                response_pix = response_pix * _get_blaze(blaze_params, order, w_pix)
            if fiber_throughput:
                response_pix = response_pix * get_total_throughput(w_pix * u.micron)
            fiberflat_spec[fiber][i] = response_pix

            for source in sources:
                # Photon rate density (ph/s/µm) of the source on the fine grid.
                if source in ("lfc", "hcl"):
                    density = _make_line_density(w_fine, lines[source][0], lines[source][1])
                else:
                    if source == "star":
                        # The not-a-knot cubic spline of the template, as for the line centres
                        # of the masks, through the template samples around the grid.
                        i0 = np.searchsorted(star[0], w_fine[0]) - 1
                        i1 = np.searchsorted(star[0], w_fine[-1]) + 2
                        star_spline = cubic_spline_build(star[0][i0:i1], star[1][i0:i1])
                        flux = cubic_spline_eval(star_spline, w_fine)
                        if telluric is not None:
                            flux = flux * np.interp(w_fine, telluric[0], telluric[1])
                    elif source == "sky":
                        flux = np.interp(w_fine, sky[0], sky[1], left=0.0, right=0.0)
                    else:
                        # The transmission at the rest wavelengths w / (1 + drift / c) moves the lines by the drift.
                        w_rest = doppler_shift_wave(w_fine, vel_bc=drift_etalon)
                        flux = make_etalon_transmission(w_rest, fsr, finesse)
                    density = (flux * _FLUX_UNIT * area).to_value(
                        u.ph / u.s / u.micron,
                        equivalencies=u.spectral_density(w_fine * u.micron),
                    )
                if throughput and source in ("star", "sky"):
                    density = density * get_total_throughput(w_fine * u.micron)
                density = density * blaze_fine

                # Convolved with the LSF and sampled at the pixels (e-/s per pixel).
                if use_zemax_epsf:
                    # Spread over the pixels with the Zemax effective LSF.
                    source_rate[fiber][source][i] = _convolve_epsf_lsf(
                        x_fine,
                        w_fine,
                        density,
                        psf_wavelengths,
                        epsf_lsfs,
                        oversample,
                        w_pix.size,
                    )
                else:
                    if use_zemax_elsf:
                        density = convolve_numba_1d_chromatic(density, elsfs)
                    elif lsf_model is not None:
                        density = lsf_model.convolve_spectrum(
                            w_fine,
                            density,
                            fiber=fiber,
                            order=order,
                        )
                    elif lsf is not False:
                        density = _convolve_gaussian(w_fine, density, w_fine / float(lsf))
                    # Sample at the pixel centres times the pixel width in wavelength.
                    source_rate[fiber][source][i] = np.interp(w_pix, w_fine, density) * np.abs(
                        np.gradient(w_pix),
                    )

    # With a star, each calibration source is scaled so its brightest pixel equals the brightest
    # pixel of the star's fibers (with the sky they hold).
    if len(star_fibers) > 0:
        peak_star = 0.0
        for fiber in star_fibers:
            star_sky_rate = source_rate[fiber]["star"]
            if "sky" in source_rate[fiber]:
                star_sky_rate = star_sky_rate + source_rate[fiber]["sky"]
            peak_star = max(peak_star, np.nanmax(star_sky_rate))
        for fiber, sources in fiber_sources.items():
            for source in sources:
                if source in ("etalon", "lfc", "hcl"):
                    source_rate[fiber][source] = source_rate[fiber][source] * (
                        peak_star / np.nanmax(source_rate[fiber][source])
                    )
    rate = {}
    for fiber, sources in fiber_sources.items():
        rate[fiber] = np.sum([source_rate[fiber][source] for source in sources], axis=0)

    # ---------------- Noise ----------------
    if len(star_fibers) > 0:
        snr_fibers = star_fibers
    else:
        snr_fibers = list(fiber_sources)
    if max_snr is None:
        if exposure_time is None:
            exposure_time = 0.0
    else:
        peak_rate = max(np.nanmax(rate[fiber]) for fiber in snr_fibers)
        exposure_time = float(max_snr) ** 2 / peak_rate
        logger.info("max_snr=%.1f gives exposure_time=%.4g s.", max_snr, exposure_time)
    rng = np.random.default_rng(seed)
    mid_time = mjd_start + exposure_time / 2 / 86400
    l1.meta.exposure_time = float(exposure_time)
    l1.meta.mjd_mid = mid_time
    for fiber in fiber_sources:
        r = rate[fiber]
        if max_snr is None:
            spec = r
            var_poisson = np.zeros_like(r)
            spec_err = np.zeros_like(r)
        else:
            expected = np.clip(np.nan_to_num(r, nan=0.0), 0.0, None)
            spec = np.where(
                np.isfinite(r),
                rng.poisson(expected * exposure_time) / exposure_time,
                np.nan,
            )
            var_poisson = expected / exposure_time
            spec_err = np.sqrt(var_poisson)
        if flux_density:
            pixel_width = np.abs(np.gradient(wave[fiber], axis=1))
            spec = spec / pixel_width
            spec_err = spec_err / pixel_width
            var_poisson = var_poisson / pixel_width**2
        dq = np.where(np.isfinite(spec), 0, DQ_FLAGS["DO_NOT_USE"]).astype(np.uint32)
        setattr(l1, f"spec_uncal_fib{fiber}", spec.astype(np.float32))
        setattr(l1, f"spec_uncal_err_fib{fiber}", spec_err.astype(np.float32))
        setattr(l1, f"spec_uncal_var_poisson_fib{fiber}", var_poisson.astype(np.float32))
        setattr(l1, f"spec_uncal_var_rnoise_fib{fiber}", np.zeros(r.shape, dtype=np.float32))
        setattr(l1, f"spec_uncal_dq_fib{fiber}", dq)
        setattr(l1, f"wave_fib{fiber}", wave[fiber].copy())
        setattr(l1, f"mid_time_fib{fiber}", np.full(r.shape, mid_time))
        setattr(
            l1,
            f"barycorr_fib{fiber}",
            Table({"MJDUTC": [mid_time], "MBJD": [mid_time], "BERV": [berv]}),
        )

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

    with HISPECCalibrationStore() as store:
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
        with HISPECCalibrationStore() as store:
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
        selector = WavelengthSolutionSelector(
            cal_type=_WAVESOL_CAL_TYPES[value],
            fallback_cal_types=[],
        )
        return _select_calibration(l1, selector)
    return _get_calibration(value, l1)


def _add_calibration_row(model, cal_model, role: str) -> None:
    """Adds a row for ``cal_model`` to the model's calibrations table, with the same columns primitives write."""
    import hispecdrp

    meta = cal_model.meta
    model.calibrations.add_row(
        {
            "CAL_ROLE": role,
            "FILENAME": meta.filename or "None",
            "TIME_APPLIED": datetime.datetime.now().isoformat(timespec="microseconds"),
            "CAL_TYPE": meta.cal_type,
            "DATETIME_OBS": meta.datetime_obs or "None",
            "LAST_PROCESSED": meta.last_processed or None,
            "ID": meta.cal_id,
            "CLASS": "simulate_L1",
            "DRP_VERSION": meta.drp_version or hispecdrp._version.__version__,
        },
    )


def _make_fiberflat(l1, wave, fiberflat_spec) -> datamodels.FiberflatModel:
    """
    Returns a FiberflatModel whose spectrum is the blaze × throughput applied to each fiber.

    Stage 2 blaze correction divides by this spectrum, so it removes exactly what was applied.
    """
    fiberflat = datamodels.FiberflatModel(
        meta={
            "spectrograph": l1.meta.spectrograph,
            "instrument_name": l1.meta.instrument_name,
            "order_start": l1.meta.order_start,
            "order_end": l1.meta.order_end,
            "mjd_start": l1.meta.mjd_start,
        },
    )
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
    efficiency = np.asarray(
        blaze_efficiency_sinc(blaze_angle, order, groove_spacing, wave * u.micron),
    )
    return np.nan_to_num(efficiency, nan=0.0)


def _make_line_density(
    wave_fine: np.ndarray,
    line_wave: np.ndarray,
    line_rate: np.ndarray,
) -> np.ndarray:
    """
    Returns the photon rate density on a fine grid of a list of unresolved lines.

    Each line's rate is split between the two grid samples around its wavelength, in proportion
    to how close it is to each, so the line keeps its rate and its centroid. A sample's share is
    divided by its width in wavelength to give a density. Lines outside the grid are left out.

    Parameters
    ----------
    wave_fine : np.ndarray
        The wavelengths of the fine grid in microns, increasing or decreasing.
    line_wave : np.ndarray
        The line wavelengths in microns.
    line_rate : np.ndarray
        The rate of each line in ph/s.

    Returns
    -------
    np.ndarray
        The photon rate density on the grid in ph/s/µm.
    """
    if wave_fine[-1] < wave_fine[0]:
        return _make_line_density(wave_fine[::-1], line_wave, line_rate)[::-1]
    inside = (line_wave >= wave_fine[0]) & (line_wave < wave_fine[-1])
    line_wave = line_wave[inside]
    line_rate = line_rate[inside]
    j = np.searchsorted(wave_fine, line_wave, side="right") - 1
    frac = (line_wave - wave_fine[j]) / (wave_fine[j + 1] - wave_fine[j])
    rate_fine = np.zeros(wave_fine.size)
    np.add.at(rate_fine, j, line_rate * (1 - frac))
    np.add.at(rate_fine, j + 1, line_rate * frac)
    return rate_fine / np.abs(np.gradient(wave_fine))


def _convolve_gaussian(wave: np.ndarray, spec: np.ndarray, fwhm: np.ndarray) -> np.ndarray:
    """
    Convolves a spectrum with a Gaussian whose width changes along the spectrum, and returns it.

    ``wave`` must be a uniform grid. ``fwhm`` gives the Gaussian FWHM at each sample, in the same
    units as ``wave``.
    """
    from ..datamodels.gausslsf import _make_gaussians_chromatic, _make_kernel_grid

    step = float(wave[1] - wave[0])
    kernel_grid = _make_kernel_grid(step, fwhm, 5.0)
    kernels = _make_gaussians_chromatic(kernel_grid, fwhm)
    return convolve_numba_1d_chromatic(spec, kernels)
