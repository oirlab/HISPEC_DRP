from .base_model import CalibrationModel
from .extensions import (
    create_chebyshev_extensions,
    create_dataspec_extensions,
    create_hclfitparam_extensions,
    create_specdq_extensions,
    create_wave_extensions,
)
from .mixins import FiberAttributeProxyMixin


__all__ = ["HCLWavesolModel"]


class HCLWavesolModel(FiberAttributeProxyMixin, CalibrationModel):
    """
    The wavelength solution from the uranium hollow cathode lamp (HCL).
    """

    EXTENSIONS = {
        **create_dataspec_extensions(prefix="SPEC", title="HCL spectrum.", units="e-/s"),
        **create_specdq_extensions(title="HCL spectrum data quality."),
        **create_wave_extensions(title="HCL spectrum wavelength grid."),
        **create_chebyshev_extensions(),
        **create_hclfitparam_extensions(),
    }

    CAL_TYPE = "hcl_wavesol"

    def on_init(self):
        super().on_init()
        self.meta.set_default("exposure_type", "SPEC")
        if self.meta.target_name is None:
            spectrograph = self.meta.spectrograph
            if spectrograph is not None:
                self.meta.target_name = f"HCL-{spectrograph[0].upper()}"

    @property
    def primary_extension_name(self):
        for fiber in range(1, self.config.num_fibers + 1):
            if self.has_extension_value(f"spec_fib{fiber}"):
                return f"spec_fib{fiber}"
            if self.has_extension_value(f"wave_fib{fiber}"):
                return f"wave_fib{fiber}"
        return None
