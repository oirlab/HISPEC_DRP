import os

from datetime import datetime

from hispecdrp import datamodels
from hispecdrp.pipelines import Stage0Pipeline
from hispecdrp.simulations.simulate_cals import get_zemax_sim_cal_paths
from hispecdrp.simulations.simulate_ramp import simulate_ramp

from .utils import _run_pipeline_perf

# The star is a PHOENIX model.
TEMPLATE = {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}


def _get_stage0_prim_args(cals : dict, max_cores : int, quicklook : bool = False) -> dict:
    """Returns the arguments of each Stage 0 primitive, with the calibration file paths in ``cals``."""
    prim_args = {prim: {} for prim in Stage0Pipeline.PRIMITIVES.keys()}
    prim_args['dq_init']['dq'] = cals['dq']
    prim_args['saturation_check']['saturation'] = cals['saturation']
    prim_args['bias_sub']['bias'] = cals['bias']
    prim_args['nonlin_corr']['nonlin'] = cals['nonlin']
    prim_args['jump_detec']['method'] = 'tpd'
    prim_args['jump_detec']['gain'] = cals['gain']
    prim_args['jump_detec']['rn'] = cals['rn']
    prim_args['ramp_fit']['jwst_jump_detection'] = False
    prim_args['ramp_fit']['jwst_jump_rejection_threshold'] = 4.0
    prim_args['ramp_fit']['gain'] = cals['gain']
    prim_args['ramp_fit']['rn'] = cals['rn']
    prim_args['dark_sub']['dark'] = cals['dark']
    prim_args['gain_corr']['gain'] = cals['gain']
    prim_args['detflat_corr']['detflat'] = cals['detflat']

    for prim in prim_args:
        prim_args[prim]['max_cores'] = max_cores

    if quicklook:
        prim_args['jump_detec']['run'] = False
        prim_args['ramp_fit']['method'] = 'ols'

    return prim_args


def _create_stage0_input(spectrograph : str, cals : dict, n_reads : int, output_dir : str) -> str:
    """Simulates a ramp of a star in fiber 1 with the detector cals in ``cals``, saves it and returns its path."""

    # The detector cals the ramp is read out with
    gain = datamodels.open(cals['gain']).gain
    flat = datamodels.open(cals['detflat']).flat
    bias_model = datamodels.open(cals['bias'])
    dark = datamodels.open(cals['dark']).rate
    read_noise = datamodels.open(cals['rn']).rn

    # The light is placed with the Zemax model's own wavelengths, which the Zemax cals go with.
    ramp_model, _ = simulate_ramp(
        spectrograph=spectrograph,
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band='J',
        n_reads=n_reads,
        wavesol=None,
        gain=gain,
        flat=flat,
        bias=bias_model.bias,
        ktc_noise=bias_model.ktc,
        dark=dark,
        read_noise=read_noise,
    )

    filepath = os.path.join(output_dir, "simulated_ramp.fits")
    ramp_model.save(filepath=filepath)
    return filepath


def run_perf_stage0(
    output_dir : str,
    n_reads : int = 2,
    max_cores : int = 1,
    save_result : bool = True,
    quicklook : bool = False
):
    """Runs Stage 0 on a simulated BSPEC ramp with the Zemax simulated cals and saves the runtime and peak memory of each primitive to a CSV file in ``output_dir``."""
    spectrograph = 'BSPEC'
    cals = get_zemax_sim_cal_paths(spectrograph)

    ramp_filepath = _create_stage0_input(spectrograph, cals, n_reads, output_dir)

    prim_args = _get_stage0_prim_args(cals=cals, max_cores=max_cores, quicklook=quicklook)

    results = _run_pipeline_perf(
        pipeline_class=Stage0Pipeline,
        input=ramp_filepath,
        primitives=prim_args,
        output_dir=output_dir,
        save_result=save_result,
    )

    # Save timing results
    output_path = os.path.join(
        output_dir,
        f'perf_Stage0Pipeline{'FULL' if not quicklook else 'QL'}_nreads={n_reads}_max_cores={max_cores}_{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}.csv'
    )
    results.write(output_path, format='csv', overwrite=True)
