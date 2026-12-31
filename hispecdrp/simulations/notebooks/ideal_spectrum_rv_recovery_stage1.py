"""Recover injected RVs from noiseless PHOENIX L1 spectra."""

from pathlib import Path
import os

import numpy as np

from hispecdrp.driver.logging import quiet_pipeline_logging
from hispecdrp.primitives.utils.ccf.line_masks import (
    get_line_mask_path,
    make_line_mask_from_template,
)
from hispecdrp.primitives.wavesol.set_wavesol_primitive import SetInitialWLSPrimitive
from hispecdrp.simulations.e2e import run_e2e_sim_stellar_rv
from hispecdrp.simulations.simulate_cals import get_zemax_sim_cal_paths
from hispecdrp.simulations.simulate_level1 import simulate_L1

OUT = Path("/path/to/test_data/ideal_spectrum_rv_recovery_stage1")
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HISPECDRP_CACHE", str(OUT / "cache"))
os.environ["HISPECDRP_KOA_CONNECT_REMOTE"] = "false"

TEMPLATE = {"teff": 3000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}
VEL_STAR = np.arange(-20.0e3, 20.0e3 + 1.0, 5000.0)
make_line_mask_from_template(TEMPLATE, min_prominence=0.01, max_match_distance=200.0)
cals = get_zemax_sim_cal_paths("BSPEC")
mask_path = get_line_mask_path(TEMPLATE)

for vel_star in VEL_STAR:
    model, _ = simulate_L1(
        "BSPEC",
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band="J",
        vel_target=vel_star,
        wavesol=cals["zemax_wavesol"],
        include_blaze=False,
        include_throughput=False,
        seed=1,
    )
    with quiet_pipeline_logging():
        model = SetInitialWLSPrimitive.call(
            model, wavesol=cals["lfc_wavesol_L1"], save_result=False
        )
        products = run_e2e_sim_stellar_rv(
            model,
            stage2_params={
                "sky_sub": {"run": False},
                "blaze_corr": {
                    "fiberflat": cals["pixel_width_fiberflat"],
                    "remove_lamp_spectrum": False,
                    "run": True,
                },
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
