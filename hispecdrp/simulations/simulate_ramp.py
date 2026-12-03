"""
This module simulates up-the-ramp (UTR) reads of a star, so an L0 comes out of real ramp fitting.

:func:`simulate_ramp` renders the same noiseless rate map as
:func:`~hispecdrp.simulations.simulate_level0.simulate_L0` with
:func:`~hispecdrp.simulations.simulate_level0.make_rate_map`, selects the detector calibrations from
the calibration DB and reads the rate map out as a ramp with :func:`make_ramp_from_rate_map`.
Running :class:`~hispecdrp.pipelines.Stage0Pipeline` on the ramp, with the same calibration DB,
gives the L0.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .. import datamodels
from ..datamodels import hispec_config
from .simulate_level0 import make_rate_map
from .simulate_level1 import _select_calibration
from .utils import _resolve_simulation_mjd_start
from .utr import create_ramp

logger = logging.getLogger(__name__)

__all__ = ["make_ramp_from_rate_map", "simulate_ramp"]


def simulate_ramp(
    spectrograph: str,
    template: Any = None,
    mag_ab: float | None = None,
    mag_vega: float | None = None,
    filter_band: str | None = None,
    vel_star: float = 0.0,
    vel_bc: float = 0.0,
    orders: list[int] | None = None,
    mjd_start: float | None = None,
    max_snr: float | None = None,
    n_reads: int | None = None,
    readtime: float = 1.7,
    wavesol: Any = "lfc",
    blaze: bool = True,
    throughput: bool = True,
    sky_fiber: bool = False,
    etalon_fiber: bool = False,
    tellurics: bool = False,
    seed: int | None = None,
) -> tuple[datamodels.RampModel, dict[str, datamodels.CalibrationModel]]:
    """
    Simulates a ramp of a star and returns it with the detector calibrations it was made with.

    The noiseless rate map comes from :func:`~hispecdrp.simulations.simulate_level0.make_rate_map`,
    so the star, sky and etalon are rendered exactly as in
    :func:`~hispecdrp.simulations.simulate_level0.simulate_L0`. The gain, detector flat, bias, dark
    and read noise are selected from the calibration DB, and :func:`make_ramp_from_rate_map` reads
    the rate map out with them. A ramp always has Poisson, read and kTC noise. No nonlinearity is
    applied, which matches the straight-line nonlinearity cal of the simulated cal DB.

    The length of the ramp is set by ``max_snr`` or by ``n_reads``; give exactly one of them. With
    ``max_snr``, the exposure time is chosen as in ``simulate_L0``, so the brightest pixel of fiber 1
    collects ``max_snr**2`` electrons, and the number of reads is rounded up to cover it. The signal
    collects between the first and the last read, so the exposure time is
    ``(n_reads - 1) * readtime``.

    Parameters
    ----------
    spectrograph : str
        The spectrograph, 'BSPEC' or 'RSPEC'.
    template : str, path, tuple or dict
        The stellar template, as for ``simulate_L0``.
    mag_ab, mag_vega : float or None
        The 2MASS magnitude of the star, in AB or Vega. One of them is required.
    filter_band : str
        The 2MASS band of the magnitude, 'J', 'H' or 'K'.
    vel_star : float
        The stellar radial velocity in m/s.
    vel_bc : float
        The barycentric velocity in m/s.
    orders : list of int or None
        The echelle orders to simulate. The other orders are left dark. If None, all orders of the
        spectrograph are simulated.
    mjd_start : float or None
        The MJD of the first read. If None, a fixed default is used.
    max_snr : float or None
        The Poisson SNR of the brightest fiber 1 pixel, which sets the number of reads. It can't be
        combined with ``n_reads``.
    n_reads : int or None
        The number of reads in the ramp, at least 2. It can't be combined with ``max_snr``.
    readtime : float
        The time between reads in seconds.
    wavesol : str, CalibrationModel or None
        The wavelength solution that places the light on the detector, as for ``simulate_L0``.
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
    ramp : RampModel
        The simulated ramp in DN, with shape (Nreads, Nrows, Ncols).
    cals : dict
        The detector calibrations the ramp was made with: ``'gain'``, ``'detflat'``, ``'bias'``,
        ``'dark'`` and ``'rn'``.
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

    # ---------------- Noiseless rate map ----------------
    rate, peak_rate_fib1, object_fibers = make_rate_map(
        spectrograph=spectrograph,
        template=template,
        mag_ab=mag_ab,
        mag_vega=mag_vega,
        filter_band=filter_band,
        vel_star=vel_star,
        vel_bc=vel_bc,
        orders=orders,
        mjd_start=mjd_start,
        wavesol=wavesol,
        blaze=blaze,
        throughput=throughput,
        sky_fiber=sky_fiber,
        etalon_fiber=etalon_fiber,
        tellurics=tellurics,
    )

    # ---------------- Number of reads ----------------
    if max_snr is not None:
        n_reads = int(np.ceil(float(max_snr) ** 2 / peak_rate_fib1 / readtime)) + 1
        n_reads = max(n_reads, 2)
        logger.info("max_snr=%.1f gives n_reads=%d with readtime=%.3g s.", max_snr, n_reads, readtime)
    exposure_time = (n_reads - 1) * readtime

    # ---------------- Metadata ----------------
    all_orders = hispec_config.HISPECConfig.get_order_list(spectrograph)
    mjd_start = _resolve_simulation_mjd_start(mjd_start)
    meta = {
        "spectrograph": spectrograph,
        "instrument_name": "HISPEC",
        "exposure_type": "SPEC",
        "order_start": all_orders[0],
        "order_end": all_orders[-1],
        "mjd_start": mjd_start,
        "mjd_mid": mjd_start + exposure_time / 2 / 86400,
        "exposure_time": float(exposure_time),
        "object_fiber1": object_fibers[1],
        "object_fiber2": object_fibers[2],
        "object_fiber3": object_fibers[3],
        "filename": "simulated_ramp.fits",
    }

    # ---------------- Detector calibrations ----------------
    from ..calibrations import BiasSelector, DarkSelector, DetectorFlatSelector, GainSelector, ReadNoiseSelector

    meta_model = datamodels.RampModel(meta=meta)
    cals = {
        "gain": _select_calibration(meta_model, GainSelector()),
        "detflat": _select_calibration(meta_model, DetectorFlatSelector()),
        "bias": _select_calibration(meta_model, BiasSelector()),
        "dark": _select_calibration(meta_model, DarkSelector()),
        "rn": _select_calibration(meta_model, ReadNoiseSelector()),
    }

    # ---------------- Ramp ----------------
    ramp = make_ramp_from_rate_map(
        rate=rate,
        cals=cals,
        n_reads=n_reads,
        readtime=readtime,
        meta=meta,
        seed=seed,
    )
    return ramp, cals


def make_ramp_from_rate_map(
    rate: np.ndarray,
    cals: dict[str, datamodels.CalibrationModel],
    n_reads: int,
    readtime: float = 1.7,
    meta: dict | None = None,
    seed: int | None = None,
) -> datamodels.RampModel:
    """
    Reads a rate map out as a ramp with the given detector calibrations and returns it as a RampModel.

    The rate map is in e-/s per pixel. The calibrations store the gain in e-/DN and the bias, kTC
    noise, dark and read noise in DN, so they are converted to electrons for
    :func:`~hispecdrp.simulations.utr.create_ramp`. Poisson, read and kTC noise are added, no
    nonlinearity is applied, and the reads are clipped and rounded to uint16 as on the detector.

    Parameters
    ----------
    rate : np.ndarray
        The rate map in e-/s per pixel, with shape (Nrows, Ncols).
    cals : dict
        The detector calibrations ``'gain'``, ``'detflat'``, ``'bias'``, ``'dark'`` and ``'rn'``.
    n_reads : int
        The number of reads in the ramp.
    readtime : float
        The time between reads in seconds.
    meta : dict or None
        The metadata of the ramp. The ``mjd_start`` in it is the time of the first read; if it is
        missing, a fixed default is used.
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

    gain = np.asarray(cals["gain"].gain, dtype=np.float64)
    ramp_dict = create_ramp(
        source=np.asarray(rate, dtype=np.float32),
        readtime=readtime,
        n_reads=n_reads,
        gain=gain,
        flat=cals["detflat"].flat,
        bias=cals["bias"].bias * gain,
        dark=cals["dark"].rate * gain,
        read_noise=cals["rn"].rn * gain,
        kTC_noise=cals["bias"].ktc * gain,
        nonlin_coeffs=None,
        poisson_noise=True,
        mjd_start=mjd_start,
        convert_to_uint16=True,
        clip_ramps=True,
        seed=seed,
    )
    ramp_meta = dict(meta)
    ramp_meta.update(ramp_dict["meta"])
    return datamodels.RampModel(data=ramp_dict["data"], dq_raw=ramp_dict["dq_raw"], meta=ramp_meta)
