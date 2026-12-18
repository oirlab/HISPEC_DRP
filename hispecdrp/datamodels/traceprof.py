import numpy as np

from .base_model import CalibrationModel
from .extensions import IMAGE_HDU
from .mixins import FiberAttributeProxyMixin


__all__ = ["TraceProfModel"]


class TraceProfModel(FiberAttributeProxyMixin, CalibrationModel):
    """
    The 2-D spatial profile of each fiber, which comes from a fiberflat.
    """

    EXTENSIONS = {
        "PROF": IMAGE_HDU(
            np.float32,
            shape=("DETECTOR_SIZE_Y", "DETECTOR_SIZE_X"),
            enumerate="FIB",
            title="2-D spatial profile (fiberflat).",
            default=0,
        ),
        "PROF_ERR": IMAGE_HDU(
            np.float32,
            shape=("DETECTOR_SIZE_Y", "DETECTOR_SIZE_X"),
            enumerate="FIB",
            title="Profile errors for fiber #.",
            default=0,
        ),
    }

    CAL_TYPE = "traceprof"

    def on_init(self):
        super().on_init()
        self.meta.set_default("exposure_type", "SPEC")
        self.meta.set_default("target_name", "WHITELIGHT")
