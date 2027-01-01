"""Tests for ``DetectorFlatCorrectionPrimitive``."""

import numpy as np

from hispecdrp import DetectorFlatCorrectionPrimitive, datamodels


def test_detflat_primitive():
    """Checks that the rate is divided by the flat, that the relative errors are added in quadrature and that the flat DQ is ORed into the DQ."""
    rate = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    rate_err = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    input_model = datamodels.L0Model(
        rate=rate.copy(),
        rate_err=rate_err.copy(),
    )

    flat = np.array([[2.0, 4.0], [0.5, 1.0]], dtype=np.float32)
    flat_err = np.array([[0.2, 0.4], [0.05, 0.1]], dtype=np.float32)
    flat_dq = np.array([[0, 1], [2, 4]], dtype=np.uint32)
    detflat_model = datamodels.DetectorFlatModel(flat=flat, flat_err=flat_err, dq=flat_dq)

    model_result = DetectorFlatCorrectionPrimitive.call(
        input_model,
        detflat=detflat_model,
        save_result=False,
    )

    expected_rate = rate / flat
    np.testing.assert_array_equal(model_result.rate, expected_rate)
    np.testing.assert_allclose(
        model_result.rate_err,
        expected_rate * np.sqrt((rate_err / rate) ** 2 + (flat_err / flat) ** 2),
        rtol=1e-6,
    )
    np.testing.assert_array_equal(model_result.dq, flat_dq)
