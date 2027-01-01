from collections.abc import Sequence

from hispecdrp import datamodels

from ...primitives import (
    BlazeCorrectionPrimitive,
    CalculateChebyshev2DWLSPrimitive,
    CoaddSpectraPrimitive,
    FitHCLLinesPrimitive,
    RegisterCalibrationPrimitive,
)
from ..calibration_pipeline_base import CalibrationPipeline


__all__ = ["ProcessHCLPipeline"]


class ProcessHCLPipeline(CalibrationPipeline):
    """
    Processes 1D hollow cathode lamp (HCL) data into a wavelength calibration model.

    This pipeline performs the following steps:

    - :class:`~hispecdrp.primitives.CoaddSpectraPrimitive`
    - :class:`~hispecdrp.primitives.BlazeCorrectionPrimitive`
    - :class:`~hispecdrp.primitives.line_fitting.fit_hcl_lines_primitive.FitHCLLinesPrimitive`
    - :class:`~hispecdrp.primitives.wavesol.wavesol_cheb2d_primitive.CalculateChebyshev2DWLSPrimitive`
    - :class:`~hispecdrp.primitives.RegisterCalibrationPrimitive` (for the wavelength solution)
    """

    PRIMITIVES = {
        "coadd_spectra": CoaddSpectraPrimitive,
        "blaze_corr": BlazeCorrectionPrimitive,
        "fit_hcl_lines": FitHCLLinesPrimitive,
        "hcl_wavesol": CalculateChebyshev2DWLSPrimitive,
        "register_wave_cal": RegisterCalibrationPrimitive,
    }

    def _perform(self):

        # Load input models
        if not isinstance(self.dataset, Sequence):
            input_models = [datamodels.open(self.dataset)]
        else:
            input_models = [datamodels.open(m) for m in self.dataset]

        # Group by like fiber
        hcl_groups = self.group_hcl_spectra(input_models)

        # Coadd models
        hcl_models_L1_coadded = {}
        for fiber_group in hcl_groups:
            hcl_models_L1_coadded[fiber_group] = self.coadd_spectra.apply(
                hcl_groups[fiber_group],
                do_fibers=fiber_group,
            )

        # Apply blaze correction to coadded models
        hcl_models_L2_coadded = {}
        for fiber_group in hcl_groups:
            hcl_models_L2_coadded[fiber_group] = self.blaze_corr.apply(
                hcl_models_L1_coadded[fiber_group],
                do_fibers=fiber_group,
            )

        # Fit HCL lines for all models
        line_fit_models = {}
        for fiber_group in hcl_groups:
            line_fit_models[fiber_group] = self.fit_hcl_lines.apply(
                hcl_models_L2_coadded[fiber_group],
                do_fibers=fiber_group,
            )

        # Compute wavelength solution
        wavesols = {}
        for fiber_group in hcl_groups:
            wavesol_result = self.hcl_wavesol.apply(
                line_fit_models[fiber_group],
                do_fibers=fiber_group,
            )
            self.register_wave_cal.apply(wavesol_result)
            wavesols[fiber_group] = wavesol_result

        wavesols = list(wavesols.values())

        if not isinstance(self.dataset, Sequence):
            wavesols = wavesols[0]

        # Return output
        return dict(output=dict(wavesol=wavesols))

    @staticmethod
    def group_hcl_spectra(models: list[datamodels.DataModel]):
        """
        Finds the fibers that carry an HCL spectrum and returns the models grouped by them.

        All models are assumed to share the same object_fiber configuration, so the HCL fibers are
        found from the first model and applied to the whole list. A single HCL fiber is the group's
        key; several HCL fibers are keyed by the tuple of their numbers.

        Parameters
        ----------
        models : list[datamodels.DataModel]
            The input data models to group.

        Returns
        -------
        hcl_groups : dict[int | tuple[int, ...], list[datamodels.DataModel]]
            A dictionary with one key (fiber number, or tuple of fiber numbers) that maps to all of
            the input models.

        Raises
        ------
        ValueError
            If no fiber carries an HCL object.
        """
        m0 = models[0]
        hcl_fibers = []
        for fiber in range(1, m0.num_fibers + 1):
            fiber_obj = m0.meta.get(f"object_fiber{fiber}")
            if fiber_obj is not None and fiber_obj.lower() == "hcl":
                hcl_fibers.append(fiber)

        if not hcl_fibers:
            raise ValueError("No HCL spectra found in any fiber.")

        key = hcl_fibers[0] if len(hcl_fibers) == 1 else tuple(hcl_fibers)
        return {key: list(models)}
