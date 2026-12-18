"""Tests for ``CheckSaturationPrimitive``."""

import numpy as np

from hispecdrp import CheckSaturationPrimitive, datamodels
from hispecdrp.datamodels.dqflags import DQ_FLAGS


def test_saturation_primitive():
    """Checks that reads at or above the saturation threshold are flagged from the first saturated read on, and that the saturation DQ is ORed into the DQ."""
    Nreads, Nrows, Ncols = 4, 2, 2
    sat_thresh_value = 1000

    # Ramps of 100 DN, except pixel (1, 1), which goes above the threshold from read 2 on.
    ramp_data = np.full((Nreads, Nrows, Ncols), 100, dtype=np.uint16)
    ramp_data[2:, 1, 1] = sat_thresh_value + 10
    ramp_model = datamodels.RampModel(data=ramp_data.copy())

    sat_thresh = np.full((Nrows, Ncols), sat_thresh_value, dtype=np.uint16)
    sat_dq = np.array([[0, 1], [0, 0]], dtype=np.uint32)
    saturation_model = datamodels.SaturationModel(sat_thresh=sat_thresh, dq=sat_dq)

    model_result = CheckSaturationPrimitive.call(
        ramp_model,
        saturation=saturation_model,
        save_result=False,
    )

    # Pixel (1, 1) is flagged SATURATED and DO_NOT_USE from read 2 on, and nothing else is flagged.
    expected_dq_raw = np.zeros((Nreads, Nrows, Ncols), dtype=np.uint8)
    expected_dq_raw[2:, 1, 1] = DQ_FLAGS["SATURATED"] | DQ_FLAGS["DO_NOT_USE"]
    np.testing.assert_array_equal(model_result.dq_raw, expected_dq_raw)
    np.testing.assert_array_equal(model_result.dq, sat_dq)
