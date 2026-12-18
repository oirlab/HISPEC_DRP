"""Tests for ``NonlinearCorrectionPrimitive``."""

import numpy as np

from hispecdrp import NonlinearCorrectionPrimitive, datamodels
from hispecdrp.datamodels.dqflags import DQ_FLAGS


def test_nonlin_primitive():
    """Checks that the correction polynomial is applied to each ramp relative to its first read, that reads above nonlin_max are flagged and that the nonlinearity DQ is ORed into the DQ."""
    Nreads, Nrows, Ncols = 4, 2, 2

    # Ramps with an offset of 100 DN that rise by 1000 DN per read, except pixel (1, 1), which rises by 2000 DN per read.
    ramp_data = np.zeros((Nreads, Nrows, Ncols), dtype=np.uint16)
    ramp_data[:] = 100 + 1000 * np.arange(Nreads)[:, None, None]
    ramp_data[:, 1, 1] = 100 + 2000 * np.arange(Nreads)
    ramp_model = datamodels.RampModel(data=ramp_data.copy())

    # Correction P(x) = x + 1e-5 x^2, with the coefficients stored lowest order first.
    coeffs = np.zeros((3, Nrows, Ncols), dtype=np.float64)
    coeffs[1] = 1.0
    coeffs[2] = 1e-5
    nonlin_max = np.full((Nrows, Ncols), 3500, dtype=np.uint16)
    nonlin_dq = np.array([[0, 1], [0, 0]], dtype=np.uint32)
    nonlin_model = datamodels.NonlinearCorrectionModel(
        coeffs=coeffs,
        nonlin_max=nonlin_max,
        dq=nonlin_dq,
    )

    model_result = NonlinearCorrectionPrimitive.call(
        ramp_model,
        nonlin=nonlin_model,
        save_result=False,
    )

    # The polynomial acts on the signal above the first read, and the first read is added back.
    ramp_float = ramp_data.astype(np.float32)
    signal = ramp_float - ramp_float[0]
    expected_data = ramp_float[0] + signal + 1e-5 * signal**2
    np.testing.assert_allclose(model_result.data, expected_data, rtol=1e-6)

    # Only pixel (1, 1) goes above nonlin_max (3500 DN), from read 2 on (4100 + 160 DN).
    expected_dq_raw = np.zeros((Nreads, Nrows, Ncols), dtype=np.uint8)
    expected_dq_raw[2:, 1, 1] = DQ_FLAGS["NON_LINEAR"] | DQ_FLAGS["DO_NOT_USE"]
    np.testing.assert_array_equal(model_result.dq_raw, expected_dq_raw)
    np.testing.assert_array_equal(model_result.dq, nonlin_dq)
