"""
Builds simulated HISPEC calibrations and the simulated inputs they are made from.

Port of the scripts ``create_hispec_detector_cals.py``, ``create_hispec_wavesol_cals.py``,
``create_hispec_fiberflat_cals.py`` and ``create_hispec_lfc_cals.py``. Calibrations are registered
in the calibration store at ``KOA_CALIBRATION_CACHE`` unless ``register=False``.

`make_hispec_cals` makes the calibrations for BSPEC and RSPEC in dependency order:

1. Detector cals (`make_stage0_cals` defaults at full detector size, reference pixels flagged in the DQ),
   with a straight-line nonlinearity cal, since the simulated reads are linear.
2. ZEMAX wavelength solution from the HDF model (``zemax_wavesol``), the initial wavesol of the
   fiberflat pipeline.
3. First-pass trace positions, trace profiles and fiberflat from fiberflat rate maps rendered with
   the ZEMAX model's wavelengths, and a first-pass LFC wavesol from one noiseless simulated LFC
   rate map extracted with them. None of these are registered.
4. Second-pass fiberflat cals from fiberflat rate maps rendered with the first-pass LFC wavesol,
   not registered, and the LFC wavesol and LSF from the same LFC rate map extracted with them.
5. Trace positions, trace profiles and fiberflat from fiberflat rate maps rendered with the LFC
   wavesol of step 4, like the star spectra of ``simulate_L0``. A rate map holds the flux density
   times each pixel's wavelength width, so a fiberflat rendered with other wavelengths than the star
   has other pixel widths, and dividing the star by it leaves their ratio in the blaze-corrected
   spectrum.
6. HCL wavesol from one noiseless simulated HCL rate map, extracted with the cals of step 5.

Every input frame is noiseless, and each cal is made from one frame, except the fiberflat cals,
which need one frame per illuminated fiber. Nothing is coadded.

`make_gascell_L0` simulates gas cell inputs; nothing from it goes in the calibrations.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

import astropy.time
import astropy.units as u
import numpy as np

from .. import datamodels
from ..calibrations import HISPECCalibrationStore
from ..pipelines import ProcessFiberflatsPipeline, ProcessHCLPipeline, ProcessLFCPipeline, Stage1Pipeline
from ..primitives.blaze_correction.blaze_correction_primitive import lamp_spectrum_shape
from ..primitives.line_fitting.fit_lfc_lines_primitive import gen_lfc_modes
from ..primitives.line_fitting.fit_hcl_lines_primitive import HCL_LINELIST_FILENAME, _read_linelist
from ..primitives.wavesol.gascell_utils import read_gascell_fts
from ..utils.resources import get_resource_path
from .simulate_rate_map import SimulateRateMap, get_zemax_wavelength_solution

__all__ = [
    "add_noise_L0",
    "get_sim_cal",
    "get_zemax_sim_cal_paths",
    "get_zemax_sim_cals",
    "make_dq_array_refchan",
    "make_fiberflat_L0",
    "make_fiberflat_cals",
    "make_gascell_L0",
    "make_hispec_cals",
    "make_lfc_L0",
    "make_lfc_cals",
    "make_stage0_cals",
    "make_hcl_L0",
    "make_hcl_cals",
    "make_zemax_wavesol",
    "normalize_whitelight",
]

#DATETIME_OBS = "2026-08-26T00:00:00.000"
DATETIME_OBS = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
SHAPE = datamodels.HISPECConfig.DETECTOR_SIZE
FIBERS = [i for i in range(1, datamodels.HISPECConfig.num_fibers+1)]

# Temperature (K) of the white-light lamp of the simulated fiberflats and gas-cell frames.
LAMP_TEMPERATURE = 1000.0

# Module-level generator: reproducible across a session, but each call draws new noise,
# without reseeding the global np.random state.
RNG = np.random.default_rng(1)


def _register(model, register: bool = True):
    """Register model in the calibration store and return its path, or return the model if register is False."""
    if not register:
        return model
    with HISPECCalibrationStore(connect_remote=False) as store:
        path, _ = store.register_calibration(model)
    return path


def get_sim_cal(cal_type: str, spectrograph: str) -> datamodels.CalibrationModel:
    """
    Returns the calibration of the given type and spectrograph from the calibration store that
    KOA_CALIBRATION_CACHE points at, opened as a model.

    The store must hold exactly one calibration of that type for that spectrograph, as a store
    made by `make_hispec_cals` does, so no selection by date is needed.
    """
    with HISPECCalibrationStore(connect_remote=False) as store:
        records = [r for r in store.query(cal_type=cal_type) if r['spectrograph'] == spectrograph]
        assert len(records) == 1, f"Expected one {cal_type} for {spectrograph} in the cal DB, found {len(records)}."
        path, _ = store.get_calibration(records[0])
    return datamodels.open(path)


#######################
#### L0 noise #########
#######################

def add_noise_L0(
    model : datamodels.DataModel,
    max_snr : float,
    exposure_time : float | None = None,
    rn : float = 1.0,
    copy : bool = False,
    solve_for : str = 'rate',
):
    """
    Bring a noiseless L0 rate map to a peak SNR, then add Poisson and read noise.

    The brightest pixel is given SNR ``max_snr`` for the read noise ``rn``, either by
    rescaling the rate at a fixed exposure time (``solve_for='rate'``) or by keeping the
    rate and solving for the exposure time (``solve_for='exposure_time'``). The variances
    are computed from the noiseless rate, and ``rate_err = sqrt(var_poisson + var_rnoise)``,
    the same convention as ramp fitting. A Gaussian draw with that error is then added
    to the rate.

    Parameters
    ----------
    model : datamodels.DataModel
        L0 model with a noiseless ``rate`` in e-/s.
    max_snr : float
        SNR of the brightest pixel.
    exposure_time : float | None
        Exposure time in s for ``solve_for='rate'``. Defaults to ``model.meta.exposure_time``,
        or 60 s if unset. Must be None for ``solve_for='exposure_time'``.
    rn : float
        Effective read noise of the exposure in e-.
    copy : bool
        If True, modify a copy of the input model; otherwise modify it in place. Default is False.
    solve_for : str
        What to change to reach ``max_snr``:

        - ``'rate'``: rescale the rate at the given exposure time.
        - ``'exposure_time'``: keep the rate, solve for the exposure time and write it to
          ``model.meta.exposure_time``.

    Returns
    -------
    datamodels.DataModel
        Model with noisy ``rate``, ``rate_err`` in e-/s, and ``rate_var_poisson`` and
        ``rate_var_rnoise`` in (e-/s)^2.
    """
    if solve_for not in ('rate', 'exposure_time'):
        raise ValueError(f"solve_for must be 'rate' or 'exposure_time', got {solve_for!r}")
    if solve_for == 'exposure_time' and exposure_time is not None:
        raise ValueError("exposure_time is solved for with solve_for='exposure_time'; don't pass it")
    if copy:
        model = model.copy()
    rate = np.asarray(model.rate, dtype=np.float64)
    peak_rate = np.nanmax(rate)

    # Peak counts N with N / sqrt(N + rn^2) = max_snr
    snr2 = float(max_snr)**2
    peak_counts = (snr2 + np.sqrt(snr2**2 + 4 * snr2 * rn**2)) / 2

    # Reach the peak counts by scaling the rate, or by choosing the exposure time
    if solve_for == 'rate':
        if exposure_time is None:
            exposure_time = model.meta.exposure_time or 60.0
        t = float(exposure_time)
        rate = rate * peak_counts / (peak_rate * t)
    else:
        t = peak_counts / peak_rate
        model.meta.exposure_time = t

    # Variances of the rate (e-/s)^2: Poisson N/t^2 = rate/t, read noise rn^2/t^2
    var_poisson = np.clip(rate, 0, None) / t
    var_rnoise = np.full(rate.shape, rn**2 / t**2)
    rate_err = np.sqrt(var_poisson + var_rnoise)

    model.rate = (rate + RNG.normal(0.0, rate_err)).astype(np.float32)
    model.rate_err = rate_err.astype(np.float32)
    model.rate_var_poisson = var_poisson.astype(np.float32)
    model.rate_var_rnoise = var_rnoise.astype(np.float32)
    return model


#########################
#### Detector cals ######
#########################

def make_dq_array_refchan(
    shape : tuple[int, int] | None = None,
    refpix : bool = True
) -> np.ndarray:
    """DQ map with the 4 reference pixels on every edge and the 64-column reference channel flagged."""
    if shape is None:
        shape = SHAPE
    dq = np.zeros(shape, dtype=np.uint32)
    if refpix:
        Nrefpix = 4
        channel_size = 64
        refpix_dq_val = datamodels.DQ_FLAGS['REFERENCE_PIXEL']
        dq[:, :Nrefpix] |= refpix_dq_val
        dq[:, -Nrefpix:] |= refpix_dq_val
        dq[:Nrefpix, :] |= refpix_dq_val
        dq[-Nrefpix:, :] |= refpix_dq_val
        dq[:, :channel_size] |= refpix_dq_val
    return dq


def make_stage0_cals(
    shape : tuple[int, int],
    nonlin_coeffs : np.ndarray | None = None,
    meta : dict | None = None,
    read_noise : float | None = 5.0,
    gain : float | None = 1.1,
    bias : float | None = 1000.0,
    kTC_noise : float | None = 50.0,
    dark_current : float | None = 0.0,
    flat_level : float | None = 1.0,
    dq : np.ndarray | None = None,
    sat_thresh : int | None = None,
    register : bool = True,
) -> dict:
    """Stage 0 detector cals of shape (Nrows, Ncols), each a constant map.

    read_noise, bias, kTC_noise and dark_current are in electrons and are divided by the gain to
    store them in DN. Set any of read_noise, gain, bias, dark_current or flat_level to None to skip
    that cal; the nonlinearity cal is only made when nonlin_coeffs (highest order first) is given.

    If dq is given, it is the DQ map of the dq cal and is attached to every other cal; otherwise the
    dq cal is all zeros. If sat_thresh is given, the saturation threshold (DN) is that constant;
    otherwise the SaturationModel default is used.

    Returns ``{name: path}`` of the registered cals, or ``{name: model}`` if register is False.
    """
    cals = {}

    # --- Create DQ init map ---
    if dq is not None:
        cals['dq'] = datamodels.DQModel(dq=dq, meta=meta)
    else:
        cals['dq'] = datamodels.DQModel(shape=shape, meta=meta)
    dq_kwargs = {'dq': cals['dq'].dq} if dq is not None else {}

    if nonlin_coeffs is not None:
        nonlin_coeffs = np.broadcast_to(nonlin_coeffs[::-1, None, None], (np.size(nonlin_coeffs), *shape))
        nonlin_max = np.full(shape, fill_value=0.9 * np.iinfo(np.uint16).max, dtype=np.uint16)
        cals['nonlin'] = datamodels.NonlinearCorrectionModel(
            coeffs=nonlin_coeffs,
            nonlin_thresh=nonlin_max,
            nonlin_max=nonlin_max,
            dq=cals['dq'].dq,
            meta=meta,
        )

    # --- Create saturation threshold map ---
    if sat_thresh is not None:
        cals['saturation'] = datamodels.SaturationModel(
            sat_thresh=np.full(shape, sat_thresh, dtype=np.uint16),
            meta=meta,
            **dq_kwargs,
        )
    else:
        cals['saturation'] = datamodels.SaturationModel(shape=shape, meta=meta, **dq_kwargs)

    # --- Create gain map ---
    if gain is not None:
        cals['gain'] = datamodels.GainModel(
            gain=np.full(shape, gain, dtype=np.float32),
            cov=np.zeros((2, 2, *shape), dtype=np.float32),
            meta=meta,
            **dq_kwargs,
        )

    gain_map = cals['gain'].gain if 'gain' in cals else np.ones(shape, dtype=np.float32)

    # --- Create bias map ---
    if bias is not None:
        cals['bias'] = datamodels.BiasModel(
            bias=np.full(shape, bias / gain_map, dtype=np.float32),  # Bias DataModel in DN
            ktc=np.full(shape, kTC_noise / gain_map, dtype=np.float32),  # KTC noise in DN RMS
            meta=meta,
            **dq_kwargs,
        )

    # --- Create read noise map ---
    if read_noise is not None:
        cals['rn'] = datamodels.ReadNoiseModel(
            rn=np.full(shape, read_noise, dtype=np.float32) / gain_map,  # read noise DataModel in DN RMS
            meta=meta,
            **dq_kwargs,
        )

    # --- Create dark current map ---
    if dark_current is not None:
        cals['dark'] = datamodels.DarkModel(
            rate=np.full(shape, dark_current / gain_map, dtype=np.float32),  # dark current DataModel in DN
            meta=meta,
            **dq_kwargs,
        )

    # --- Create detector flat ---
    if flat_level is not None:
        cals['detflat'] = datamodels.DetectorFlatModel(
            flat=np.full(shape, flat_level, dtype=np.float32),
            meta=meta,
            **dq_kwargs,
        )

    if register:
        for name, model in cals.items():
            cals[name] = _register(model)

    return cals


#######################################
#### ZEMAX wavelength solution ####
#######################################

def make_zemax_wavesol(spectrograph: str, register : bool = True):
    """The wavelength solution of the HDF model as a SimulatedWavesolModel (cal type ``zemax_wavesol``).

    Returns the path of the registered cal, or the model if register is False.
    """
    wave = get_zemax_wavelength_solution(spectrograph)
    model = datamodels.SimulatedWavesolModel(
        meta={'spectrograph': spectrograph, 'datetime_obs': DATETIME_OBS, 'origin': 'KECK'},
    )
    for fiber in wave:
        orders = list(wave[fiber].keys())
        arr2d = np.full((len(orders), 4096), np.nan, dtype=np.float64)
        for i, order in enumerate(orders):
            arr2d[i, :] = wave[fiber][order]['wavelength']
        model[fiber].wave = arr2d
    return _register(model, register)


###################
#### Fiberflats ####
###################

def normalize_whitelight(wave: np.ndarray, spec: np.ndarray, flux_int: float = 100E-9) -> np.ndarray:
    """Scale spec so its integral over wave is flux_int."""
    return spec * (flux_int / np.trapezoid(spec, wave))


def make_fiberflat_L0(
    spectrograph: str,
    do_fibers: int | list[int],
    output_dir: str,
    wavesol: datamodels.CalibrationModel | None = None,
) -> datamodels.L0Model:
    """Simulate a noiseless 1000 K white-light rate map in the fibers do_fibers, save it as L0 and return the model.

    The rate map is rendered with the wavelengths of ``wavesol``, or of the ZEMAX model when it is
    None. The file goes in output_dir with the suffix ``FIBERFLAT-FIB<fibers>`` (e.g. ``FIBERFLAT-FIB2``).
    """
    do_fibers = [int(f) for f in np.atleast_1d(do_fibers)]
    dq = make_dq_array_refchan()
    meta = {'datetime_obs': DATETIME_OBS, 'spectrograph': spectrograph, 'exposure_type': 'SPEC', 'exposure_time': 60.0}
    mjd_start = astropy.time.Time(meta['datetime_obs'], format='isot', scale='utc').mjd

    input_wave = np.arange(0.9, 2.5, 2.5e-6) * u.micron
    input_flux = normalize_whitelight(input_wave.value, lamp_spectrum_shape(input_wave.value, temperature_k=LAMP_TEMPERATURE))
    srm = SimulateRateMap(spectrograph)
    for fiber in do_fibers:
        srm.set_fiber_spectrum(
            input_wave,
            input_flux * u.erg / u.s / u.cm**2 / u.micron,
            fiber=fiber,
            continuous=True,
        )
    rate = srm.create_native_rate_map(wavesol=wavesol).astype(np.float32)

    model = datamodels.L0Model(
        rate=rate,
        rate_err=np.zeros_like(rate),
        rate_var_rnoise=np.zeros_like(rate),
        rate_var_poisson=np.zeros_like(rate),
        dq=dq,
        mid_time=np.full(rate.shape, mjd_start + (meta['exposure_time'] / 2) / 86400, dtype=np.float64),
        meta=meta,
    )
    model.meta.target_name = 'FIBERFLAT'
    model.meta.noiseless = True
    for fiber in range(1, model.num_fibers + 1):
        setattr(
            model.meta,
            f'object_fiber{fiber}',
            'WHITELIGHT' if fiber in do_fibers else 'BLOCKED'
        )
    #model.config.set_meta_defaults(model)
    model.save(output_dir=output_dir, suffix='FIBERFLAT-FIB' + ''.join(str(f) for f in do_fibers))
    return model


def make_fiberflat_cals(fiberflats_L0: list, register: bool = True, wavesol=None) -> dict:
    """Run ProcessFiberflatsPipeline with default settings on the fiberflat L0s (models or paths) to make the
    trace position, trace profile and fiberflat cals. The wavesol is ``wavesol`` (a model, path or cal ID)
    if given, and otherwise comes from the store.

    Returns ``{name: path}`` of the registered cals, or ``{name: model}`` if register is False.
    """
    ff_models_L0 = [datamodels.open(ff) for ff in fiberflats_L0]
    primitives = {
        'register_tracepos_cal': {'run': False},
        'register_traceprof_cal': {'run': False},
        'register_fiberflat_cal': {'run': False},
    }
    if wavesol is not None:
        primitives['set_wavesol'] = {'wavesol': wavesol}
    ff_results = ProcessFiberflatsPipeline.call(ff_models_L0, primitives=primitives, save_result=False)

    paths = {}
    for key, name in (('trace_pos', 'tracepos'), ('trace_prof', 'traceprof'), ('fiberflat', 'fiberflat')):
        model = ff_results[key]
        model.meta.origin = 'KECK'
        paths[name] = _register(model, register)
    return paths


############
#### LFC ####
############

def make_lfc_L0(
    spectrograph: str,
    do_fibers: int | list[int] | None = None,
) -> datamodels.L0Model:
    """
    Simulate a noiseless LFC rate map in all three fibers.
    """
    SPEC = spectrograph[0].upper()
    lfc_params = datamodels.HISPECConfig.lfc_params[f'LFC-{SPEC}']
    lfc_wavelengths, _, _ = gen_lfc_modes(
        nu0=lfc_params['nu0'],
        delta_nu=lfc_params['delta_nu'],
        wave_min=0.96,
        wave_max=2.5,
    )
    srm = SimulateRateMap(spectrograph)
    if do_fibers is None:
        do_fibers = range(1, datamodels.HISPECConfig.num_fibers + 1)
    for fiber in do_fibers:
        srm.set_fiber_spectrum(
            lfc_wavelengths * u.um,
            np.ones_like(lfc_wavelengths) * u.erg / u.s,
            fiber=fiber,
            continuous=False,
        )
    rate = srm.create_native_rate_map().astype(np.float32)
    model = datamodels.L0Model(
        rate=rate,
        meta={
            'spectrograph': spectrograph,
            'datetime_obs': DATETIME_OBS,
            'target_name': f'LFC-{SPEC}',
            'object_fiber1': f'LFC-{SPEC}',
            'object_fiber2': f'LFC-{SPEC}',
            'object_fiber3': f'LFC-{SPEC}',
            'origin': 'KECK',
            'noiseless': True,
        },
    )
    return model


def make_lfc_cals(lfc_L0, tracepos, traceprof, fiberflat, register: bool = True, wavesol=None) -> dict:
    """Run Stage1Pipeline and then ProcessLFCPipeline with default settings on the LFC L0 (a model or path)
    to make the LFC wavesol and LSF cals.

    The LFC is extracted with the trace position and trace profile cals ``tracepos`` and
    ``traceprof`` and blaze corrected with the ``fiberflat`` cal (models or paths), not with the
    ones in the store. The initial wavesol is ``wavesol`` (a model, path or cal ID) if given, and
    otherwise comes from the store. All three fibers carry the LFC, so there is one fiber group
    with one wavesol and one LSF. Returns ``{name: path}`` of the registered cals, or
    ``{name: model}`` if register is False.
    """
    stage1_primitives = {'spec_extract': {'tracepos': tracepos, 'traceprof': traceprof}}
    if wavesol is not None:
        stage1_primitives['set_wavesol'] = {'wavesol': wavesol}
    models_L1 = Stage1Pipeline.call(
        [datamodels.open(lfc_L0)],
        save_result=False,
        primitives=stage1_primitives,
    )
    primitives = {
        'blaze_corr': {'fiberflat': fiberflat},
        'register_wave_cal': {'run': False},
        'register_lsf_cal': {'run': False},
    }
    result = ProcessLFCPipeline.call(models_L1, primitives=primitives, save_result=False)
    (wavesol,) = result['wavesol']
    (lsf,) = result['lsf']
    paths = {}
    for name, model in (('lfc_wavesol', wavesol), ('lsf', lsf)):
        model.meta.origin = 'KECK'
        paths[name] = _register(model, register)
    return paths


#####################################
#### Hollow cathode lamp (HCL) ####
#####################################

def make_hcl_L0(
    spectrograph: str,
    do_fibers: int | list[int] | None = None,
) -> datamodels.L0Model:
    """
    Simulates a noiseless rate map of the uranium hollow cathode lamp (HCL) in the fibers do_fibers and returns it.

    The lines are the vacuum wavelengths and relative photon fluxes of ``HCL_lines_nir.txt``, the
    same list :class:`~hispecdrp.primitives.line_fitting.fit_hcl_lines_primitive.FitHCLLinesPrimitive`
    fits. Each line is rendered as an unresolved line with a photon rate equal to its relative flux,
    in ph/s. By default all three fibers are lit.
    """
    linelist_path = get_resource_path(HCL_LINELIST_FILENAME)
    wave, flux = _read_linelist(linelist_path)
    srm = SimulateRateMap(spectrograph)
    if do_fibers is None:
        do_fibers = FIBERS
    do_fibers = [int(f) for f in np.atleast_1d(do_fibers)]
    for fiber in do_fibers:
        srm.set_fiber_spectrum(
            wave * u.micron,
            flux * u.ph / u.s,
            fiber=fiber,
            continuous=False,
        )
    rate = srm.create_native_rate_map().astype(np.float32)
    model = datamodels.L0Model(
        rate=rate,
        meta={
            'spectrograph': spectrograph,
            'datetime_obs': DATETIME_OBS,
            'exposure_type': 'SPEC',
            'exposure_time': 60.0,
            'target_name': 'HCL',
            'origin': 'KECK',
            'noiseless': True,
        },
    )
    for fiber in range(1, model.num_fibers + 1):
        setattr(model.meta, f'object_fiber{fiber}', 'HCL' if fiber in do_fibers else 'BLOCKED')
    return model


def make_hcl_cals(hcl_L0, register: bool = True) -> dict:
    """
    Runs Stage1Pipeline and then ProcessHCLPipeline with default settings on the HCL L0 (a model or
    path) and returns the HCL wavelength solution cal.

    The lit fibers form one fiber group with one wavesol. Returns ``{'hcl_wavesol': path}`` of
    the registered cal, or ``{'hcl_wavesol': model}`` if register is False.
    """
    models_L1 = Stage1Pipeline.call([datamodels.open(hcl_L0)], save_result=False)
    result = ProcessHCLPipeline.call(models_L1, primitives={'register_wave_cal': {'run': False}}, save_result=False)
    (wavesol,) = result['wavesol']
    wavesol.meta.origin = 'KECK'
    return {'hcl_wavesol': _register(wavesol, register)}


#################
#### Gas cell ####
#################

def make_gascell_L0(do_fibers: int | list[int] | None = None) -> datamodels.L0Model:
    """Simulate a noiseless RSPEC rate map of a 1000 K white light through the gas cells in the fibers do_fibers
    (default all three).

    The transmission is the total FTS transmission of all gas cells, the same reference
    FitGasCellWavesolPrimitive fits with. The gas cell is only used with RSPEC.
    """
    spectrograph = 'RSPEC'
    fts = read_gascell_fts()
    wave, transmission = fts['wavelength'], fts['transmission_tot']
    flux = normalize_whitelight(wave, lamp_spectrum_shape(wave, temperature_k=LAMP_TEMPERATURE)) * transmission
    srm = SimulateRateMap(spectrograph)
    if do_fibers is None:
        do_fibers = FIBERS
    do_fibers = [int(f) for f in np.atleast_1d(do_fibers)]
    for fiber in do_fibers:
        srm.set_fiber_spectrum(
            wave * u.micron,
            flux * u.erg / u.s / u.cm**2 / u.micron,
            fiber=fiber,
            continuous=True,
        )
    rate = srm.create_native_rate_map().astype(np.float32)
    model = datamodels.L0Model(
        rate=rate,
        meta={
            'spectrograph': spectrograph,
            'datetime_obs': DATETIME_OBS,
            'exposure_type': 'SPEC',
            'exposure_time': 60.0,
            'target_name': 'GASCELL',
            'origin': 'KECK',
            'noiseless': True,
        },
    )
    for fiber in range(1, model.num_fibers + 1):
        setattr(model.meta, f'object_fiber{fiber}', 'GASCELL' if fiber in do_fibers else 'BLOCKED')
    return model


###########################
#### All calibrations ####
###########################

def make_hispec_cals(output_dir: str) -> dict[str, dict[str, str]]:
    """Build and register all shared calibrations; L0/L1 inputs are saved under output_dir.

    For BSPEC and RSPEC: the detector cals, the simulated wavesol, the fiberflat cals, the LFC wavesol
    and LSF, and the HCL wavesol. Returns ``{spectrograph: {name: path}}``.
    """
    os.makedirs(output_dir, exist_ok=True)
    paths = {}
    for spectrograph in ('BSPEC', 'RSPEC'):
        out = paths[spectrograph] = {}
        out.update(make_stage0_cals(
            shape=SHAPE,
            nonlin_coeffs=np.array([1.0, 0.0]),  # A straight line: the reads are linear.
            dq=make_dq_array_refchan(),
            meta={'spectrograph': spectrograph, 'datetime_obs': DATETIME_OBS, 'origin': 'KECK'},
        ))
        out['zemax_wavesol'] = make_zemax_wavesol(spectrograph)
        # One noiseless LFC rate map; simulated cals never need coadding.
        lfc_model_L0 = make_lfc_L0(spectrograph)
        lfc_model_L0.save(output_dir=output_dir, suffix='LFC')
        out['lfc_L0'] = lfc_model_L0._filepath
        # First pass: fiberflat cals rendered with the ZEMAX wavelengths, and the LFC cals extracted
        # with them. Neither is registered. The fiberflat L0 files are overwritten by later passes.
        ff_models_L0 = [make_fiberflat_L0(spectrograph, fiber, output_dir) for fiber in FIBERS]
        ff_cals = make_fiberflat_cals(ff_models_L0, register=False)
        lfc_cals = make_lfc_cals(lfc_model_L0, ff_cals['tracepos'], ff_cals['traceprof'], ff_cals['fiberflat'], register=False)
        # Second pass: fiberflat cals rendered with the first-pass LFC wavesol, and the registered
        # LFC cals extracted with them.
        ff_models_L0 = [make_fiberflat_L0(spectrograph, fiber, output_dir, wavesol=lfc_cals['lfc_wavesol']) for fiber in FIBERS]
        ff_cals = make_fiberflat_cals(ff_models_L0, register=False)
        out.update(make_lfc_cals(lfc_model_L0, ff_cals['tracepos'], ff_cals['traceprof'], ff_cals['fiberflat']))
        del lfc_model_L0, lfc_cals, ff_cals
        # The registered fiberflat cals are rendered with the registered LFC wavesol, like the star spectra.
        lfc_wavesol = get_sim_cal('lfc_wavesol', spectrograph)
        ff_models_L0 = [make_fiberflat_L0(spectrograph, fiber, output_dir, wavesol=lfc_wavesol) for fiber in FIBERS]
        out['fiberflat_L0'] = [model._filepath for model in ff_models_L0]
        out.update(make_fiberflat_cals(ff_models_L0))
        del ff_models_L0
        hcl_model_L0 = make_hcl_L0(spectrograph)
        hcl_model_L0.save(output_dir=output_dir, suffix='HCL')
        out['hcl_L0'] = hcl_model_L0._filepath
        out.update(make_hcl_cals(hcl_model_L0))
        del hcl_model_L0
    return paths


def get_zemax_sim_cals(spectrograph: str) -> dict[str, datamodels.CalibrationModel]:
    """
    Builds the simulated calibrations that go with stars rendered with the Zemax model's own
    wavelengths and returns them in memory.

    They are the stage 0 detector cals, made as `make_hispec_cals` makes them (``'dq'``,
    ``'nonlin'``, ``'saturation'``, ``'gain'``, ``'bias'``, ``'rn'``, ``'dark'`` and
    ``'detflat'``), the ``'zemax_wavesol'``, and the ``'tracepos'``, ``'traceprof'`` and
    ``'fiberflat'`` cals made from one fiberflat per fiber rendered with the Zemax wavelengths
    (``wavesol=None``) and given the ``zemax_wavesol``. They also hold the ``'lfc_wavesol'`` and
    ``'lsf'`` cals of `make_lfc_cals`, made from one noiseless LFC rate map rendered with the Zemax
    wavelengths, extracted with those fiberflat cals and given the ``zemax_wavesol`` as its initial
    wavesol. None of them is saved or registered in a cal DB. The fiberflat L0 frames they are made
    from are saved in a temporary directory that is deleted afterward.

    Parameters
    ----------
    spectrograph : str
        The spectrograph, 'BSPEC' or 'RSPEC'.

    Returns
    -------
    dict
        The calibration models, keyed by the names above.
    """
    import tempfile

    spectrograph = spectrograph.upper()
    cals = make_stage0_cals(
        shape=SHAPE,
        nonlin_coeffs=np.array([1.0, 0.0]),  # A straight line: the reads are linear.
        dq=make_dq_array_refchan(),
        meta={'spectrograph': spectrograph, 'datetime_obs': DATETIME_OBS, 'origin': 'KECK'},
        register=False,
    )
    cals['zemax_wavesol'] = make_zemax_wavesol(spectrograph, register=False)
    with tempfile.TemporaryDirectory() as tmp_dir:
        ff_models_L0 = [make_fiberflat_L0(spectrograph, fiber, tmp_dir, wavesol=None) for fiber in FIBERS]
        cals.update(make_fiberflat_cals(ff_models_L0, register=False, wavesol=cals['zemax_wavesol']))
    lfc_model_L0 = make_lfc_L0(spectrograph)
    cals.update(make_lfc_cals(
        lfc_model_L0,
        cals['tracepos'],
        cals['traceprof'],
        cals['fiberflat'],
        register=False,
        wavesol=cals['zemax_wavesol'],
    ))
    return cals


def get_zemax_sim_cal_paths(spectrograph: str, remake: bool = False) -> dict[str, str]:
    """
    Returns the file paths of the calibrations of `get_zemax_sim_cals`, and builds and saves them
    the first time.

    The files are ``<name>.fits`` in ``test_calibrations/<spectrograph>/`` of the HISPEC DRP cache
    (``$HISPECDRP_CACHE``). If they are all there, they are reused; otherwise, or if remake is
    True, the calibrations are built with `get_zemax_sim_cals` and saved there. Nothing is
    registered in a cal DB.

    Parameters
    ----------
    spectrograph : str
        The spectrograph, 'BSPEC' or 'RSPEC'.
    remake : bool
        Whether to rebuild the calibrations even if their files are all there. Default is False.

    Returns
    -------
    dict
        The path of each calibration, keyed by the names of `get_zemax_sim_cals`.
    """
    from ..utils.cache import get_cache_dir

    spectrograph = spectrograph.upper()
    cal_dir = os.path.join(get_cache_dir(), 'test_calibrations', spectrograph)
    names = ('dq', 'nonlin', 'saturation', 'gain', 'bias', 'rn', 'dark', 'detflat', 'zemax_wavesol', 'tracepos', 'traceprof', 'fiberflat', 'lfc_wavesol', 'lsf')
    paths = {}
    for name in names:
        paths[name] = os.path.join(cal_dir, f'{name}.fits')
    have_all = all(os.path.isfile(path) for path in paths.values())
    if have_all and not remake:
        return paths

    os.makedirs(cal_dir, exist_ok=True)
    cals = get_zemax_sim_cals(spectrograph)
    for name in names:
        cals[name].save(filepath=paths[name])
    return paths
