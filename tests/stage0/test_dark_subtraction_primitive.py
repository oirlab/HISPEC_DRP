"""Tests for ``DarkSubtractionPrimitive``.
"""
import numpy as np

from hispecdrp import DarkSubtractionPrimitive
from hispecdrp import datamodels


def test_dark_subtraction_primitive():
    """Checks that the dark rate is subtracted, that the errors are added in quadrature and that the dark DQ is ORed into the DQ."""
    rate = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    rate_err = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    input_model = datamodels.L0Model(
        rate=rate.copy(),
        rate_err=rate_err.copy(),
    )

    dark_rate = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    dark_err = np.array([[0.5, 0.5], [1.0, 1.0]], dtype=np.float32)
    dark_dq = np.array([[0, 1], [2, 4]], dtype=np.uint32)
    dark_model = datamodels.DarkModel(rate=dark_rate, rate_err=dark_err, dq=dark_dq)

    model_result = DarkSubtractionPrimitive.call(input_model, dark=dark_model, save_result=False)

    np.testing.assert_array_equal(model_result.rate, rate - dark_rate)
    np.testing.assert_array_equal(model_result.rate_err, np.sqrt(rate_err**2 + dark_err**2))
    np.testing.assert_array_equal(model_result.dq, dark_dq)
