import os

from datetime import datetime

from hispecdrp.pipelines import Stage1Pipeline
from hispecdrp.simulations.simulate_cals import get_zemax_sim_cal_paths
from hispecdrp.simulations.simulate_level0 import simulate_L0

from .utils import _run_pipeline_perf

# The star is a PHOENIX model.
TEMPLATE = {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}


def _get_stage1_prim_args(cals : dict, max_cores : int, quicklook : bool = False) -> dict:
    """Returns the arguments of each Stage 1 primitive, with the calibration file paths in ``cals``."""
    prim_args = {prim: {} for prim in Stage1Pipeline.PRIMITIVES.keys()}
    prim_args['spec_extract']['method'] = 'optimal'
    prim_args['spec_extract']['tracepos'] = cals['tracepos']
    prim_args['spec_extract']['traceprof'] = cals['traceprof']
    prim_args['set_wavesol']['wavesol'] = cals['zemax_wavesol']

    for prim in prim_args:
        prim_args[prim]['max_cores'] = max_cores

    if quicklook:
        prim_args['spec_extract']['method'] = 'box'
        prim_args['spec_extract']['extraction_aperture'] = 3

    return prim_args


def _create_stage1_input(spectrograph : str, output_dir : str) -> str:
    """Simulates a noiseless L0 of a star in fiber 1, saves it and returns its path."""

    # The light is placed with the Zemax model's own wavelengths, which the Zemax cals go with.
    model_L0 = simulate_L0(
        spectrograph=spectrograph,
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band='J',
        wavesol=None,
    )

    filepath = os.path.join(output_dir, "simulated_L0.fits")
    model_L0.save(filepath=filepath)
    return filepath


def run_perf_stage1(
    output_dir : str,
    max_cores : int = 1,
    save_result : bool = True,
    quicklook : bool = False
):
    """Runs Stage 1 on a simulated BSPEC L0 with the Zemax simulated cals and saves the runtime and peak memory of each primitive to a CSV file in ``output_dir``."""
    spectrograph = 'BSPEC'
    cals = get_zemax_sim_cal_paths(spectrograph)

    input_filepath = _create_stage1_input(spectrograph, output_dir)

    prim_args = _get_stage1_prim_args(cals=cals, max_cores=max_cores, quicklook=quicklook)

    results = _run_pipeline_perf(
        pipeline_class=Stage1Pipeline,
        input=input_filepath,
        primitives=prim_args,
        output_dir=output_dir,
        save_result=save_result,
    )

    # Save timing results
    output_path = os.path.join(
        output_dir,
        f'perf_Stage1Pipeline{'FULL' if not quicklook else 'QL'}_max_cores={max_cores}_{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}.csv'
    )
    results.write(output_path, format='csv', overwrite=True)
