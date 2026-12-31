"""Recover injected RVs from PHOENIX ramps reduced through Stages 0-2."""

from pathlib import Path
import os

import numpy as np

from hispecdrp.driver.logging import quiet_pipeline_logging
from hispecdrp.primitives.utils.ccf.line_masks import (
    get_line_mask_path,
    make_line_mask_from_template,
)
from hispecdrp import datamodels
from hispecdrp.simulations.e2e import run_e2e_sim_stellar_rv
from hispecdrp.simulations.simulate_cals import get_zemax_sim_cal_paths
from hispecdrp.simulations.simulate_ramp import simulate_ramp

OUT = Path("/path/to/test_data/ideal_spectrum_rv_recovery_stage0")
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HISPECDRP_CACHE", str(OUT / "cache"))
os.environ["HISPECDRP_KOA_CONNECT_REMOTE"] = "false"

TEMPLATE = {"teff": 3000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}
VEL_STAR = np.arange(-20.0e3, 20.0e3 + 1.0, 5000.0)
make_line_mask_from_template(TEMPLATE, min_prominence=0.01, max_match_distance=200.0)
cals = get_zemax_sim_cal_paths("BSPEC")
mask_path = get_line_mask_path(TEMPLATE)

for vel_star in VEL_STAR:
    gain = datamodels.open(cals["gain"])
    detflat = datamodels.open(cals["detflat"])
    bias = datamodels.open(cals["bias"])
    dark = datamodels.open(cals["dark"])
    rn = datamodels.open(cals["rn"])
    ramp, _ = simulate_ramp(
        "BSPEC",
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band="J",
        vel_target=vel_star,
        n_reads=10,
        wavesol=None,
        fibers={1: "science"},
        gain=gain.gain,
        flat=detflat.flat,
        bias=bias.bias,
        ktc_noise=bias.ktc,
        dark=dark.rate,
        read_noise=rn.rn,
        seed=1,
    )
    with quiet_pipeline_logging():
        products = run_e2e_sim_stellar_rv(
            ramp,
            stage1_params={"set_wavesol": {"wavesol": cals["lfc_wavesol_L0"]}},
            stage2_params={
                "sky_sub": {"run": False},
                "stellar_rv": {
                    "mask": str(mask_path),
                    "ccf_input_velocity": vel_star,
                    "do_fibers": ["1"],
                    "save_result": False,
                },
            },
            save_result=False,
        )
    rec = float(products["L2"].rvccfavg_fib1["RV"][0])
    print(f"inj={vel_star:+8.1f}  rec={rec:+8.2f}  d={rec-vel_star:+7.2f} m/s")
