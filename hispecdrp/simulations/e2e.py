"""
This module runs the HISPEC pipelines end to end on simulated data, to recover a stellar RV.

:func:`run_e2e_sim_stellar_rv` takes a simulated ramp, L0 or L1, such as one from
:func:`~hispecdrp.simulations.simulate_ramp.simulate_ramp`,
:func:`~hispecdrp.simulations.simulate_level0.simulate_L0` or
:func:`~hispecdrp.simulations.simulate_level1.simulate_L1`, and runs the stages that apply to it.
Making the simulated data is separate, so the input and the calibrations must be made to match:
by default the calibrations are those of stars rendered with the Zemax model's own wavelengths
(``wavesol=None`` in the simulators).
"""

import logging
from typing import Any

from .. import datamodels
from ..pipelines import Stage0Pipeline, Stage1Pipeline, Stage2Pipeline
from .simulate_cals import get_zemax_sim_cal_paths


logger = logging.getLogger(__name__)

__all__ = ["run_e2e_sim_stellar_rv"]


def run_e2e_sim_stellar_rv(
    model: Any,
    stage0_params: dict | None = None,
    stage1_params: dict | None = None,
    stage2_params: dict | None = None,
    output_dir: str | None = None,
    save_result: bool = True,
) -> dict[str, datamodels.DataModel]:
    """
    Runs the pipelines that apply to a simulated ramp, L0 or L1 and returns the products, ending
    with the L2 that holds the stellar RV.

    A ramp goes through Stage 0, 1 and 2, an L0 through Stage 1 and 2, and an L1 through Stage 2.
    Each ``stage*_params`` is the ``primitives`` dict of that pipeline, such as
    ``{'dark_sub': {'dark': path}}``. Its parameters go to the primitives as given, on top of the
    default calibrations from :func:`~hispecdrp.simulations.simulate_cals.get_zemax_sim_cal_paths`: the
    stage 0 detector cals, the Zemax trace position and trace profile cals, the ``zemax_wavesol``,
    and the Zemax fiberflat. A calibration given in the params replaces only that default. The Zemax
    fiberflat is an extracted 1000 K lamp, so Stage 2 blaze correction divides the lamp spectrum out
    of it by default (``remove_lamp_spectrum``). With a fiberflat that holds no lamp spectrum, such
    as the ``pixel_width_fiberflat``, give ``{'blaze_corr': {'remove_lamp_spectrum': False}}``.

    The stellar RV primitive needs a line mask: give ``stage2_params={'stellar_rv': {'mask': ...}}``,
    or a Gaia Teff in the input's ``meta.target_gaia_teff``.

    Parameters
    ----------
    model : RampModel, L0Model, L1Model or str
        The simulated input, or the path to it.
    stage0_params : dict or None
        Primitive parameters for :class:`~hispecdrp.pipelines.Stage0Pipeline`.
    stage1_params : dict or None
        Primitive parameters for :class:`~hispecdrp.pipelines.Stage1Pipeline`.
    stage2_params : dict or None
        Primitive parameters for :class:`~hispecdrp.pipelines.Stage2Pipeline`.
    output_dir : str or None
        The directory the pipelines save their products in. If None, the pipelines use the
        directory of the input file, or the current working directory for an input in memory.
    save_result : bool
        Whether each pipeline saves its product. Default is True.

    Returns
    -------
    dict
        The products of the stages that ran: ``'L0'`` (from Stage 0), ``'L1'`` (from Stage 1) and
        ``'L2'`` (from Stage 2).
    """
    model = datamodels.open(model)
    if not isinstance(model, (datamodels.RampModel, datamodels.L0Model, datamodels.L1Model)):
        raise TypeError(f"Expected a RampModel, L0Model or L1Model, got {type(model).__name__}.")

    cals = get_zemax_sim_cal_paths(model.meta.spectrograph)
    stage0_defaults = {
        "dq_init": {"dq": cals["dq"]},
        "saturation_check": {"saturation": cals["saturation"]},
        "bias_sub": {"bias": cals["bias"]},
        "nonlin_corr": {"nonlin": cals["nonlin"]},
        "jump_detec": {"gain": cals["gain"], "rn": cals["rn"]},
        "ramp_fit": {"gain": cals["gain"], "rn": cals["rn"]},
        "dark_sub": {"dark": cals["dark"]},
        "gain_corr": {"gain": cals["gain"]},
        "detflat_corr": {"detflat": cals["detflat"]},
    }
    stage1_defaults = {
        "spec_extract": {"tracepos": cals["tracepos"], "traceprof": cals["traceprof"]},
        "set_wavesol": {"wavesol": cals["zemax_wavesol"]},
    }
    stage2_defaults = {
        "blaze_corr": {"fiberflat": cals["fiberflat"], "remove_lamp_spectrum": True},
        "sky_sub": {"fiberflat": cals["fiberflat"]},
    }

    products = {}
    if isinstance(model, datamodels.RampModel):
        logger.info("Running Stage 0 on the simulated ramp.")
        model = Stage0Pipeline.call(
            model,
            primitives=_merge_params(stage0_defaults, stage0_params),
            output_dir=output_dir,
            save_result=save_result,
        )
        products["L0"] = model
    if isinstance(model, datamodels.L0Model):
        logger.info("Running Stage 1 on the L0.")
        model = Stage1Pipeline.call(
            model,
            primitives=_merge_params(stage1_defaults, stage1_params),
            output_dir=output_dir,
            save_result=save_result,
        )
        products["L1"] = model
    logger.info("Running Stage 2 on the L1.")
    products["L2"] = Stage2Pipeline.call(
        model,
        primitives=_merge_params(stage2_defaults, stage2_params),
        output_dir=output_dir,
        save_result=save_result,
    )
    return products


def _merge_params(defaults: dict, params: dict | None) -> dict:
    """
    Returns the primitive parameters of a pipeline: the defaults, with each parameter in
    ``params`` replacing or adding one parameter of its primitive.
    """
    merged = {alias: dict(pars) for alias, pars in defaults.items()}
    for alias, pars in (params or {}).items():
        merged.setdefault(alias, {}).update(pars)
    return merged
