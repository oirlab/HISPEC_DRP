"""Ramp mid-time must stay in MJD (days), not seconds added to MJD."""

import numpy as np

from hispecdrp import FitRampPrimitive
from hispecdrp import datamodels


def test_ramp_first_read_mjd_readout_offset_is_sub_day():
    mjd_start = 61000.0
    Nreads, Nrows, Ncols = 2, 4096, 4160
    # 180 kHz reads one 4096 x 65 channel (of the 64 default channels) in about 1.48 s.
    meta = {
        "mjd_start": mjd_start,
        "clock_rate": 180_000
    }
    model = datamodels.RampModel(
        data=np.zeros((Nreads, Nrows, Ncols), dtype=np.uint16),
        meta=meta
    )
    first_read_mjd = model.get_first_read_mjd()

    # The channels are read at the same time, so the last pixel of each channel is read (Npixels - 1) / clock_rate seconds after mjd_start.
    Npixels = Nrows * Ncols // model.meta.n_channels
    max_offset_sec = (np.max(first_read_mjd) - mjd_start) * 86400
    np.testing.assert_allclose(max_offset_sec, (Npixels - 1) / meta["clock_rate"], atol=1e-5)


def test_fit_ramp_mid_time_mjd():
    """Checks that FitRampPrimitive writes each pixel's mid-exposure time in MJD: its first-read MJD plus half the time from the first read to the last."""
    mjd_start = 60577.123
    Nreads, Nrows, Ncols = 4, 4096, 4160
    # 180 kHz reads one 4096 x 65 channel (of the 64 default channels) in about 1.48 s.
    meta = {
        "mjd_start": mjd_start,
        "clock_rate": 180_000
    }
    model = datamodels.RampModel(
        data=np.zeros((Nreads, Nrows, Ncols), dtype=np.uint16),
        meta=meta,
    )
    gain_model = datamodels.GainModel(gain=np.ones((Nrows, Ncols), dtype=np.float32))
    rn_model = datamodels.ReadNoiseModel(rn=np.full((Nrows, Ncols), 10.0, dtype=np.float32))

    first_read_mjd = model.get_first_read_mjd()
    times = model.get_delta_readtimes()

    model_result = FitRampPrimitive.call(model, gain=gain_model, rn=rn_model, save_result=False)

    # With no flagged reads, the mid time is halfway between the first and last read.
    expected_mid_offset_sec = (times[-1] - times[0]) / 2
    mid_offset_sec = (model_result.mid_time - first_read_mjd) * 86400
    np.testing.assert_allclose(mid_offset_sec, expected_mid_offset_sec, atol=1e-5)
