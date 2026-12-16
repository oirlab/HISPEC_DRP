"""Tests for ``RefPixelCorrectionPrimitive``."""

import numpy as np

from hispecdrp import RefPixelCorrectionPrimitive
from tests.test_utils import make_ramp_model


def test_refpix_primitive():
    """Checks that the reference pixel correction lowers the scatter of each read of a dark ramp with 1/f noise."""
    np.random.seed(12345)

    Nreads, Nrows, Ncols = 2, 2048, 2048
    Nchannels = 4
    read_noise = 8.5  # e-, and DN since the gain is 1

    # A dark ramp: bias, read noise and 1/f noise of 10 times the read noise.
    source = np.zeros((Nrows, Ncols), dtype=np.float32)
    ramp_model = make_ramp_model(
        source=source,
        readtime=1.7,
        n_reads=Nreads,
        gain=1.0,
        bias=1000,
        kTC_noise=0,
        read_noise=read_noise,
        poisson_noise=False,
        std_1overf=10 * read_noise,
        n_channels=Nchannels,
        vertical=True,
        convert_to_uint16=False,
        clip_ramps=True,
    )

    model_result = RefPixelCorrectionPrimitive.call(
        ramp_model.copy(),
        method='scales_drp',
        n_channels=Nchannels,
        n_ref_left=4,
        n_ref_right=4,
        run=True,
        save_result=False,
    )

    for i in range(Nreads):
        assert np.nanstd(model_result.data[i]) < 0.9 * np.nanstd(ramp_model.data[i])
