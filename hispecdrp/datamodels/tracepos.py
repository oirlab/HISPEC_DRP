import numpy as np

from .base_model import CalibrationModel
from .extensions import IMAGE_HDU
from .mixins import FiberAttributeProxyMixin


__all__ = ["TracePosModel"]


class TracePosModel(FiberAttributeProxyMixin, CalibrationModel):
    """
    The trace positions of each fiber and order, determined from fiberflats.

    The trace is measured with a Gaussian fit to the cross-dispersion profile at every pixel along
    the dispersion axis, which gives the measured positions (``POS_MEAS``) and FWHMs (``FWHM``).
    A polynomial fit to the measured positions gives ``COEFF_POS``, and ``POS`` is that polynomial
    evaluated at every pixel.
    """

    EXTENSIONS = {
        "COEFF_POS": IMAGE_HDU(
            np.float64,
            shape=("N_ORDERS", "ANY"),
            enumerate="FIB",
            title="Polynomial coefficients for the trace positions of fiber #.",
        ),
        "POS": IMAGE_HDU(
            np.float32,
            shape=("N_ORDERS", "ANY"),
            enumerate="FIB",
            title="Trace positions of fiber # from the polynomial.",
            units="Pixels",
        ),
        "POS_MEAS": IMAGE_HDU(
            np.float32,
            shape=("N_ORDERS", "ANY"),
            enumerate="FIB",
            title="Measured trace positions of fiber # (Gaussian centers, NaN where not measured).",
            units="Pixels",
        ),
        "FWHM": IMAGE_HDU(
            np.float32,
            shape=("N_ORDERS", "ANY"),
            enumerate="FIB",
            title="Measured trace FWHM of fiber # (Gaussian FWHM, NaN where not measured).",
            units="Pixels",
        ),
    }

    CAL_TYPE = "tracepos"

    def on_init(self):
        super().on_init()
        self.meta.set_default("exposure_type", "SPEC")
        self.meta.set_default("target_name", "WHITELIGHT")
