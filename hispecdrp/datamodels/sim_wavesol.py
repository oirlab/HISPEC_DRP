from .base_model import CalibrationModel
from .extensions import create_specdq_extensions, create_wave_extensions
from .mixins import FiberAttributeProxyMixin


__all__ = ["SimulatedWavesolModel"]


class SimulatedWavesolModel(FiberAttributeProxyMixin, CalibrationModel):
    """
    The wavelength solution of the ZEMAX (HDF) instrument model, with cal type ``zemax_wavesol``.

    Files and records made before the rename have the cal type ``sim_wavesol``.
    """

    EXTENSIONS = {
        **create_wave_extensions(title="Simulated wavelength solution."),
        **create_specdq_extensions(title="Simulated data quality."),
    }

    CAL_TYPE = "zemax_wavesol"

    def on_init(self):
        super().on_init()
        self.meta.set_default("exposure_type", "SPEC")
        self.meta.set_default("target_name", "NONE")
        for fiber in range(1, self.num_fibers + 1):
            self.meta.set_default(f"object_fiber{fiber}", "NONE")

    @property
    def primary_extension_name(self):
        for fiber in range(1, self.config.num_fibers + 1):
            if self.has_extension_value(f"wave_fib{fiber}"):
                return f"wave_fib{fiber}"
        return None
