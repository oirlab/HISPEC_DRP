"""Tests for ``JumpDetectionPrimitive``."""

import numpy as np

from hispecdrp import JumpDetectionPrimitive, datamodels
from tests.test_utils import make_ramp_model


def test_jump_detection_primitive():
    """Checks that both methods flag exactly the injected jumps, and that neither flags anything at a very high threshold."""
    np.random.seed(12345)

    Nrows, Ncols = 10, 10
    source = np.full((Nrows, Ncols), 10, dtype=np.float32)
    gain_model = datamodels.GainModel(gain=np.ones((Nrows, Ncols), dtype=np.float32))
    rn_model = datamodels.ReadNoiseModel(rn=np.full((Nrows, Ncols), 10.0, dtype=np.float32))

    ramp_model = make_ramp_model(
        source=source,
        readtime=1.0,
        n_reads=16,
        gain=1.0,
        flat=1,
        dark=0,
        bias=1000,
        kTC_noise=50,
        read_noise=10.0,
        poisson_noise=True,
        convert_to_uint16=True,
        nonlin_coeffs=None,
        clip_ramps=False,
    )

    # Add jumps of 100 DN, starting at the given read, to the given pixels, and mark them in the expected dq_raw.
    jump_val = 100
    reads = [2, 8, 2, 5]
    rows = [5, 5, 2, 4]
    cols = [5, 5, 6, 7]
    expected_dq_raw = np.zeros(ramp_model.dq_raw.shape, dtype=np.uint8)
    for read, row, col in zip(reads, rows, cols):
        ramp_model.data[read:, row, col] += jump_val
        expected_dq_raw[read, row, col] = np.uint8(datamodels.DQ_FLAGS["JUMP_DET"])

    model_result = JumpDetectionPrimitive.call(
        ramp_model.copy(),
        gain=gain_model,
        rn=rn_model,
        method="jwst",
        rejection_threshold=6.0,
        save_result=False,
    )
    np.testing.assert_array_equal(model_result.dq_raw, expected_dq_raw)

    model_result = JumpDetectionPrimitive.call(
        ramp_model.copy(),
        gain=gain_model,
        rn=rn_model,
        method="tpd",
        rejection_threshold=5.0,
        save_result=False,
    )
    np.testing.assert_array_equal(model_result.dq_raw, expected_dq_raw)

    # At this threshold, no jumps are found.
    no_jumps = np.zeros(ramp_model.dq_raw.shape, dtype=np.uint8)

    model_result = JumpDetectionPrimitive.call(
        ramp_model.copy(),
        gain=gain_model,
        rn=rn_model,
        method="jwst",
        rejection_threshold=100.0,
        save_result=False,
    )
    np.testing.assert_array_equal(model_result.dq_raw, no_jumps)

    model_result = JumpDetectionPrimitive.call(
        ramp_model.copy(),
        gain=gain_model,
        rn=rn_model,
        method="tpd",
        rejection_threshold=100.0,
        save_result=False,
    )
    np.testing.assert_array_equal(model_result.dq_raw, no_jumps)
