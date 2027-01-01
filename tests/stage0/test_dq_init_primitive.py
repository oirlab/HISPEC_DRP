"""Tests for ``DQInitPrimitive``."""

import numpy as np

from hispecdrp import DQInitPrimitive, datamodels
from hispecdrp.datamodels.dqflags import DQ_FLAGS


def test_dq_init_primitive():
    """Checks that the flags of the DQ calibration are ORed into the DQ of the ramp, keeping the flags it already has."""
    ramp_data = np.array(
        [
            [[10, 20], [30, 40]],
            [[15, 25], [35, 45]],
            [[20, 30], [40, 50]],
        ],
        dtype=np.uint16,
    )
    input_dq = np.array(
        [
            [DQ_FLAGS["GOOD"], DQ_FLAGS["GOOD"]],
            [DQ_FLAGS["GOOD"], DQ_FLAGS["TELEGRAPH"]],
        ],
        dtype=np.uint32,
    )
    input_model = datamodels.RampModel(
        data=ramp_data.copy(),
        dq=input_dq.copy(),
    )

    cal_dq = np.array(
        [
            [DQ_FLAGS["GOOD"], DQ_FLAGS["HOT"]],
            [DQ_FLAGS["DEAD"] | DQ_FLAGS["DO_NOT_USE"], DQ_FLAGS["NON_SCIENCE"]],
        ],
        dtype=np.uint32,
    )
    dq_model = datamodels.DQModel(dq=cal_dq)

    model_result = DQInitPrimitive.call(input_model, dq=dq_model, save_result=False)

    expected_dq = np.array(
        [
            [DQ_FLAGS["GOOD"], DQ_FLAGS["HOT"]],
            [
                DQ_FLAGS["DEAD"] | DQ_FLAGS["DO_NOT_USE"],
                DQ_FLAGS["TELEGRAPH"] | DQ_FLAGS["NON_SCIENCE"],
            ],
        ],
        dtype=np.uint32,
    )
    np.testing.assert_array_equal(model_result.dq, expected_dq)
