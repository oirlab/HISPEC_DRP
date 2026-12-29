"""
This module simulates up-the-ramp (UTR) reads of a science target, the sky and the calibration
sources, so an L0 comes out of real ramp fitting.

:func:`simulate_ramp` renders the same noiseless rate map as
:func:`~hispecdrp.simulations.simulate_level0.simulate_L0` with
:func:`~hispecdrp.simulations.simulate_level0.make_rate_map`, selects the detector calibrations from
the calibration DB and reads the rate map out as a ramp with :func:`make_ramp_from_rate_map`.
Running :class:`~hispecdrp.pipelines.Stage0Pipeline` on the ramp, with the same calibration DB,
gives the L0.
"""

import logging
from typing import Any

import numpy as np

from .. import datamodels
from .simulate_level0 import make_rate_map
from .simulate_level1 import _select_calibration
from .utils import _get_sim_berv, _make_sim_meta, _resolve_simulation_mjd_start
from .utr import create_ramp


logger = logging.getLogger(__name__)

__all__ = ["make_ramp_from_rate_map", "simulate_ramp"]


def simulate_ramp(
    spectrograph: str,
    template: Any = None,
    mag_ab: float | None = None,
    mag_vega: float | None = None,
    filter_band: str | None = None,
    vel_target: float = 0.0,
    orders: list[int] | None = None,
    meta: dict | None = None,
    max_snr: float | None = None,
    n_reads: int | None = None,
    readtime: float = 1.7,
    wavesol: Any = "lfc",
    fibers: dict | None = None,
    include_sky: bool = False,
    include_tellurics: bool = False,
    include_blaze: bool = True,
    include_throughput: bool = True,
    gain: np.ndarray | float | bool | None = None,
    flat: np.ndarray | float | bool | None = None,
    bias: np.ndarray | float | bool | None = None,
    ktc_noise: np.ndarray | float | bool | None = None,
    dark: np.ndarray | float | bool | None = None,
    read_noise: np.ndarray | float | bool | None = None,
    nonlin_coeffs: np.ndarray | None = None,
    poisson_noise: bool = True,
    seed: int | None = None,
) -> tuple[datamodels.RampModel, dict[str, datamodels.CalibrationModel]]:
    """
    Simulates a ramp of a science target, the sky and the calibration sources and returns it with
    the detector calibrations it was made with.

    The noiseless rate map comes from :func:`~hispecdrp.simulations.simulate_level0.make_rate_map`,
    so the source of each fiber is rendered exactly as in
    :func:`~hispecdrp.simulations.simulate_level0.simulate_L0`, and :func:`make_ramp_from_rate_map`
    reads it out. By default the gain, detector flat, bias, kTC noise, dark and read noise are
    taken from the calibration DB, Poisson noise is added and no nonlinearity is applied, which
    matches the straight-line nonlinearity cal of the simulated cal DB. Each of them can instead be
    given as a value, or turned off.

    The length of the ramp is set by ``max_snr`` or by ``n_reads``; give exactly one of them. With
    ``max_snr``, the exposure time is chosen as in ``simulate_L0``, so the brightest pixel of the
    science fibers (of all fibers without a science fiber) collects ``max_snr**2`` electrons, and
    the number of reads is rounded up to cover it. The signal collects between the first and the
    last read, so the exposure time is ``(n_reads - 1) * readtime``.

    The science target is Doppler shifted by ``vel_target`` and by the exposure's barycentric
    velocity (BERV),
    which is written to ``meta.target_barycentric_velocity`` so Stage 2 uses the same value. The
    BERV is ``meta['target_barycentric_velocity']`` if given. Otherwise, for a Gaia target, it is
    computed with barycorrpy at the middle of the ramp when ``n_reads`` is given, and at
    ``mjd_start`` with ``max_snr``, whose number of reads is only known after rendering. Otherwise
    it is 0.

    Parameters
    ----------
    spectrograph : str
        The spectrograph, 'BSPEC' or 'RSPEC'.
    template : dict, tuple or None
        The template of the science target, as for ``simulate_L0``. It is required when a fiber
        holds the science target, and only then.
    mag_ab, mag_vega : float or None
        The 2MASS magnitude of the science target, in AB or Vega. One of them is required with a
        template.
    filter_band : str
        The 2MASS band of the magnitude, 'J', 'H' or 'K'.
    vel_target : float
        The radial velocity of the science target in m/s.
    orders : list of int or None
        The echelle orders to simulate. The other orders are left dark. If None, all orders of the
        spectrograph are simulated.
    meta : dict or None
        Metadata of the exposure, as for ``simulate_L0``. Its ``mjd_start`` is the MJD of the first
        read.
    max_snr : float or None
        The Poisson SNR of the brightest pixel of the science fibers, or of all fibers without a
        science fiber, which sets the number of reads. It can't be combined with ``n_reads``.
    n_reads : int or None
        The number of reads in the ramp, at least 2. It can't be combined with ``max_snr``.
    readtime : float
        The time between reads in seconds.
    wavesol : str, CalibrationModel or None
        The wavelength solution that places the light on the detector, as for ``simulate_L0``.
    fibers : dict or None
        The source of each fiber, as for
        :func:`~hispecdrp.simulations.simulate_level0.make_rate_map`. If None, the science target
        is put alone in fiber 1.
    include_sky : bool
        Whether to add the sky to each 'science' fiber.
    include_tellurics : bool
        Whether to multiply the science target by the telluric transmission, as for
        ``simulate_L0``. ``meta['airmass_start']`` and ``meta['airmass_end']`` are then required.
    include_blaze : bool
        Whether to apply the sinc² blaze of the HDF model to every fiber.
    include_throughput : bool
        Whether to apply the telescope and instrument throughput to the science target and the sky.
    gain : np.ndarray, float, bool or None
        The gain in e-/DN, as an (Nrows, Ncols) map or one value for every pixel. If None, the gain
        of the calibration DB is used. If False, the gain is 1.
    flat : np.ndarray, float, bool or None
        The detector flat, as an (Nrows, Ncols) map or one value for every pixel. If None, the
        detector flat of the calibration DB is used. If False, the flat is 1.
    bias : np.ndarray, float, bool or None
        The bias in DN, as an (Nrows, Ncols) map or one value for every pixel. If None, the bias of
        the calibration DB is used. If False or 0, no bias is added, and any noise that takes a
        read below 0 then raises an error when the reads are converted to uint16.
    ktc_noise : np.ndarray, float, bool or None
        The kTC noise of the first read in DN, as an (Nrows, Ncols) map or one value for every
        pixel. If None, the kTC noise of the calibration DB's bias is used. If False or 0, no kTC
        noise is added.
    dark : np.ndarray, float, bool or None
        The dark current in DN/s, as an (Nrows, Ncols) map or one value for every pixel. If None,
        the dark of the calibration DB is used. If False or 0, no dark current is added.
    read_noise : np.ndarray, float, bool or None
        The read noise of each read in DN, as an (Nrows, Ncols) map or one value for every pixel.
        If None, the read noise of the calibration DB is used. If False or 0, no read noise is
        added.
    nonlin_coeffs : np.ndarray or None
        The polynomial, highest order first, that maps the linear signal in DN to the read signal
        in DN, the same for every pixel. If None, no nonlinearity is applied. The calibration DB is
        not used, because its nonlinearity cal holds the correction, not this polynomial.
    poisson_noise : bool
        Whether to add Poisson noise to the collected electrons and the dark current.
    seed : int or None
        The seed of the random number generator for the noise.

    Returns
    -------
    ramp : RampModel
        The simulated ramp in DN, with shape (Nreads, Nrows, Ncols).
    cals : dict
        The detector calibrations taken from the calibration DB, among ``'gain'``, ``'detflat'``,
        ``'bias'``, ``'dark'`` and ``'rn'``. A calibration is left out when every value it would
        give is passed in or turned off.
    """
    spectrograph = spectrograph.upper()

    # ---------------- Validate options ----------------
    if (max_snr is None) == (n_reads is None):
        raise ValueError("Set exactly one of max_snr and n_reads.")
    if max_snr is not None and max_snr <= 0:
        raise ValueError(f"max_snr must be positive, got {max_snr}.")
    if n_reads is not None and n_reads < 2:
        raise ValueError(f"n_reads must be at least 2, got {n_reads}.")
    if readtime <= 0:
        raise ValueError(f"readtime must be positive, got {readtime}.")

    # ---------------- Metadata and BERV ----------------
    meta = _make_sim_meta(spectrograph, meta)
    if n_reads is not None:
        berv = _get_sim_berv(meta, meta["mjd_start"] + (n_reads - 1) * readtime / 2 / 86400)
    else:
        berv = _get_sim_berv(meta, meta["mjd_start"])
    meta["target_barycentric_velocity"] = berv

    # ---------------- Noiseless rate map ----------------
    rate, peak_rate, object_fibers, _ = make_rate_map(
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
    )

    # ---------------- Number of reads ----------------
    if max_snr is not None:
        n_reads = int(np.ceil(float(max_snr) ** 2 / peak_rate / readtime)) + 1
        n_reads = max(n_reads, 2)
        logger.info(
            "max_snr=%.1f gives n_reads=%d with readtime=%.3g s.",
            max_snr,
            n_reads,
            readtime,
        )
    exposure_time = (n_reads - 1) * readtime

    # ---------------- Metadata ----------------
    meta["mjd_mid"] = meta["mjd_start"] + exposure_time / 2 / 86400
    meta["exposure_time"] = float(exposure_time)
    for fiber, label in object_fibers.items():
        meta[f"object_fiber{fiber}"] = label
    meta.setdefault("filename", "simulated_ramp.fits")

    # ---------------- Detector calibrations ----------------
    from ..calibrations import (
        BiasSelector,
        DarkSelector,
        DetectorFlatSelector,
        GainSelector,
        ReadNoiseSelector,
    )

    # None takes the value from the calibration DB, and False turns the term off.
    meta_model = datamodels.RampModel(meta=meta)
    cals = {}
    if gain is None:
        cals["gain"] = _select_calibration(meta_model, GainSelector())
        gain = cals["gain"].gain
    elif gain is False:
        gain = 1.0
    if flat is None:
        cals["detflat"] = _select_calibration(meta_model, DetectorFlatSelector())
        flat = cals["detflat"].flat
    elif flat is False:
        flat = 1.0
    if bias is None or ktc_noise is None:
        cals["bias"] = _select_calibration(meta_model, BiasSelector())
    if bias is None:
        bias = cals["bias"].bias
    elif bias is False:
        bias = 0.0
    if ktc_noise is None:
        ktc_noise = cals["bias"].ktc
    elif ktc_noise is False:
        ktc_noise = 0.0
    if dark is None:
        cals["dark"] = _select_calibration(meta_model, DarkSelector())
        dark = cals["dark"].rate
    elif dark is False:
        dark = 0.0
    if read_noise is None:
        cals["rn"] = _select_calibration(meta_model, ReadNoiseSelector())
        read_noise = cals["rn"].rn
    elif read_noise is False:
        read_noise = 0.0

    # ---------------- Ramp ----------------
    ramp = make_ramp_from_rate_map(
        rate=rate,
        n_reads=n_reads,
        readtime=readtime,
        meta=meta,
        gain=gain,
        flat=flat,
        bias=bias,
        ktc_noise=ktc_noise,
        dark=dark,
        read_noise=read_noise,
        nonlin_coeffs=nonlin_coeffs,
        poisson_noise=poisson_noise,
        seed=seed,
    )
    return ramp, cals


def make_ramp_from_rate_map(
    rate: np.ndarray,
    n_reads: int,
    readtime: float = 1.7,
    meta: dict | None = None,
    gain: np.ndarray | float = 1.0,
    flat: np.ndarray | float = 1.0,
    bias: np.ndarray | float = 0.0,
    ktc_noise: np.ndarray | float = 0.0,
    dark: np.ndarray | float = 0.0,
    read_noise: np.ndarray | float = 0.0,
    nonlin_coeffs: np.ndarray | None = None,
    poisson_noise: bool = True,
    seed: int | None = None,
) -> datamodels.RampModel:
    """
    Reads a rate map out as a ramp with the given detector properties and returns it as a RampModel.

    The rate map is in e-/s per pixel. The bias, kTC noise, dark and read noise are given in DN, as
    the calibrations store them, so they are converted to electrons with the gain for
    :func:`~hispecdrp.simulations.utr.create_ramp`. The defaults add only the signal, with Poisson
    noise. The reads are clipped and rounded to uint16 as on the detector.

    Parameters
    ----------
    rate : np.ndarray
        The rate map in e-/s per pixel, with shape (Nrows, Ncols).
    n_reads : int
        The number of reads in the ramp.
    readtime : float
        The time between reads in seconds.
    meta : dict or None
        The metadata of the ramp. The ``mjd_start`` in it is the time of the first read; if it is
        missing, a fixed default is used.
    gain : np.ndarray or float
        The gain in e-/DN, as an (Nrows, Ncols) map or one value for every pixel.
    flat : np.ndarray or float
        The detector flat, as an (Nrows, Ncols) map or one value for every pixel.
    bias : np.ndarray or float
        The bias in DN, as an (Nrows, Ncols) map or one value for every pixel.
    ktc_noise : np.ndarray or float
        The kTC noise of the first read in DN, as an (Nrows, Ncols) map or one value for every pixel.
    dark : np.ndarray or float
        The dark current in DN/s, as an (Nrows, Ncols) map or one value for every pixel.
    read_noise : np.ndarray or float
        The read noise of each read in DN, as an (Nrows, Ncols) map or one value for every pixel.
    nonlin_coeffs : np.ndarray or None
        The polynomial, highest order first, that maps the linear signal in DN to the read signal
        in DN, the same for every pixel. If None, no nonlinearity is applied.
    poisson_noise : bool
        Whether to add Poisson noise to the collected electrons and the dark current.
    seed : int or None
        The seed of the random number generator for the noise.

    Returns
    -------
    RampModel
        The ramp in DN, with shape (Nreads, Nrows, Ncols).
    """
    if meta is None:
        meta = {}
    mjd_start = _resolve_simulation_mjd_start(meta.get("mjd_start"))

    gain = np.asarray(gain, dtype=np.float64)
    ramp_dict = create_ramp(
        source=np.asarray(rate, dtype=np.float32),
        readtime=readtime,
        n_reads=n_reads,
        gain=gain,
        flat=flat,
        bias=np.asarray(bias, dtype=np.float64) * gain,
        dark=np.asarray(dark, dtype=np.float64) * gain,
        read_noise=np.asarray(read_noise, dtype=np.float64) * gain,
        kTC_noise=np.asarray(ktc_noise, dtype=np.float64) * gain,
        nonlin_coeffs=nonlin_coeffs,
        poisson_noise=poisson_noise,
        mjd_start=mjd_start,
        convert_to_uint16=True,
        clip_ramps=True,
        seed=seed,
    )
    ramp_meta = dict(meta)
    ramp_meta.update(ramp_dict["meta"])
    # Without Poisson or read noise the ramp is noiseless, so ramp fitting gives it zero errors.
    ramp_meta["noiseless"] = not poisson_noise and not np.any(read_noise)
    return datamodels.RampModel(data=ramp_dict["data"], dq_raw=ramp_dict["dq_raw"], meta=ramp_meta)
