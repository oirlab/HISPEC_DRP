from datetime import datetime
import os

from hispecdrp.pipelines import Stage2Pipeline
from hispecdrp.primitives.utils.ccf.line_masks import LineMask, make_line_mask_from_template
from hispecdrp.simulations.simulate_cals import get_zemax_sim_cal_paths
from hispecdrp.simulations.simulate_level1 import simulate_L1

from .utils import _run_pipeline_perf


# The star is a PHOENIX model, and the CCF uses the intrinsic line mask of the same model.
TEMPLATE = {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}


def _get_stage2_prim_args(
    cals: dict,
    mask: LineMask,
    max_cores: int,
    do_orders: list[int] | None,
    do_fibers: list[str] | None,
    quicklook: bool = False,
    save_rv_preview: bool = False,
) -> dict:
    """Returns the arguments of each Stage 2 primitive, with the calibration file paths in ``cals`` and the line mask ``mask``."""
    prim_args = {prim: {} for prim in Stage2Pipeline.PRIMITIVES.keys()}
    prim_args["blaze_corr"]["fiberflat"] = cals["fiberflat"]
    prim_args["sky_sub"]["fiberflat"] = cals["fiberflat"]

    for prim in prim_args:
        prim_args[prim]["max_cores"] = max_cores

    prim_args["blaze_corr"]["do_orders"] = do_orders
    prim_args["blaze_corr"]["do_fibers"] = do_fibers
    prim_args["sky_sub"]["do_orders"] = do_orders
    prim_args["stellar_rv"]["do_orders"] = do_orders
    prim_args["stellar_rv"]["do_fibers"] = do_fibers

    prim_args["stellar_rv"]["mask"] = mask
    prim_args["stellar_rv"]["save_preview"] = save_rv_preview
    prim_args["stellar_rv"]["vel_half_window"] = 20_000.0
    prim_args["stellar_rv"]["vel_step"] = 50.0

    if quicklook:
        pass

    return prim_args


def _create_stage2_input(spectrograph: str, cals: dict, output_dir: str) -> str:
    """Simulates a noiseless L1 of a star and the sky in fiber 1 and the sky in fiber 2 with the Zemax wavelength solution and LSF in ``cals``, saves it and returns its path."""
    model_L1, _ = simulate_L1(
        spectrograph=spectrograph,
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band="J",
        wavesol=cals["zemax_wavesol"],
        lsf=cals["lsf"],
        fibers={1: ["star", "sky"], 2: "sky"},
    )

    filepath = os.path.join(output_dir, "simulated_L1.fits")
    model_L1.save(filepath=filepath)
    return filepath


def run_perf_stage2(
    output_dir: str,
    max_cores: int = 1,
    do_orders: list[int] | None = None,
    do_fibers: list[str] | None = None,
    save_result: bool = True,
    quicklook: bool = False,
    save_rv_preview: bool = False,
):
    """Runs Stage 2 on a simulated BSPEC L1 with the Zemax simulated cals and saves the runtime and peak memory of each primitive to a CSV file in ``output_dir``."""
    spectrograph = "BSPEC"
    cals = get_zemax_sim_cal_paths(spectrograph)

    input_filepath = _create_stage2_input(spectrograph, cals, output_dir)

    mask = make_line_mask_from_template(TEMPLATE)

    prim_args = _get_stage2_prim_args(
        cals=cals,
        mask=mask,
        max_cores=max_cores,
        do_orders=do_orders,
        do_fibers=do_fibers,
        quicklook=quicklook,
        save_rv_preview=save_rv_preview,
    )

    results = _run_pipeline_perf(
        pipeline_class=Stage2Pipeline,
        input=input_filepath,
        primitives=prim_args,
        output_dir=output_dir,
        save_result=save_result,
    )

    # Save timing results
    output_path = os.path.join(
        output_dir,
        f"perf_Stage2Pipeline{'FULL' if not quicklook else 'QL'}_max_cores={max_cores}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv",
    )
    results.write(output_path, format="csv", overwrite=True)
