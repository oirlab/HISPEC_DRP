"""Tests for ``BiasSubtractionPrimitive``."""

import numpy as np

from hispecdrp import datamodels
from hispecdrp.primitives.bias_subtraction.bias_primitive import BiasSubtractionPrimitive


def test_bias_subtraction_primitive():
    """Checks that the bias is subtracted from every read and that the bias DQ is ORed into the DQ."""
    ramp_data = np.array(
        [
            [[10, 20], [30, 40]],
            [[15, 25], [35, 45]],
            [[20, 30], [40, 50]],
        ],
        dtype=np.uint16,
    )
    ramp_model = datamodels.RampModel(
        data=ramp_data.copy(),
    )

    bias_map = np.array([[1, 2], [3, 4]], dtype=np.float32)
    bias_dq = np.array([[0, 1], [2, 4]], dtype=np.uint32)
    bias_model = datamodels.BiasModel(bias=bias_map, dq=bias_dq)

    out = BiasSubtractionPrimitive.call(ramp_model, bias=bias_model, save_result=False)

    np.testing.assert_array_equal(out.data, ramp_data - bias_map[None, :, :])
    np.testing.assert_array_equal(out.dq, bias_dq)
