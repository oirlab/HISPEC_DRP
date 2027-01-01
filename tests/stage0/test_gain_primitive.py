"""Unit tests for the gain correction primitive."""

import numpy as np

from hispecdrp import datamodels
from hispecdrp.primitives.gain.gain_primitive import GainCorrectionPrimitive


def test_gain_primitive():
    """Checks that the rate is converted from DN/s to e-/s with the per-pixel gain, and that the gain error is added to the rate error in quadrature."""
    Nrows, Ncols = 2, 2

    # L0 rate map in DN/s (before gain correction)
    rate_dn_s = np.ones((Nrows, Ncols), dtype=np.float32) * 10.0
    rate_err_dn_s = np.ones((Nrows, Ncols), dtype=np.float32) * 0.5
    l0_model = datamodels.L0Model(
        rate=rate_dn_s.copy(),
        rate_err=rate_err_dn_s.copy(),
    )

    # Gain calibration (e-/DN): a different gain in each pixel; pixel (0, 0) has a gain of 1, so its rate doesn't change.
    gain_map = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    cov = np.zeros((2, 2, Nrows, Ncols), dtype=np.float32)
    cov[0, 0] = 0.01  # gain variance
    gain_model = datamodels.GainModel(
        gain=gain_map,
        cov=cov,
        dq=np.zeros_like(gain_map, dtype=np.uint32),
    )

    out = GainCorrectionPrimitive.call(l0_model, gain=gain_model, save_result=False)

    # Rate should be rate_dn_s * gain -> e-/s
    expected_rate = rate_dn_s * gain_map
    np.testing.assert_allclose(out.rate, expected_rate, rtol=1e-5)

    # Error: the rate error scaled by the gain and the gain error scaled by the rate, added in quadrature.
    gain_err = np.sqrt(cov[0, 0])
    expected_err = np.sqrt((gain_map * rate_err_dn_s) ** 2 + (rate_dn_s * gain_err) ** 2)
    np.testing.assert_allclose(out.rate_err, expected_err, rtol=1e-6)
