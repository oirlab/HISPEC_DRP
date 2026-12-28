"""Tests for ``run_e2e_sim_stellar_rv``."""

import numpy as np

from hispecdrp import datamodels
from hispecdrp.primitives.utils.ccf.line_masks import make_line_mask_from_template
from hispecdrp.simulations.e2e import run_e2e_sim_stellar_rv
from hispecdrp.simulations.simulate_level0 import simulate_L0


# The star is a PHOENIX model, and the CCF uses the intrinsic line mask of the same model.
TEMPLATE = {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}


def test_run_e2e_sim_stellar_rv(zemax_cals):
    """Checks that a simulated L0 of a star and the sky goes through Stage 1 and Stage 2 and gives an L2 with a stellar RV."""
    # The light is placed with the Zemax model's own wavelengths, which the default cals of
    # run_e2e_sim_stellar_rv go with.
    model_L0 = simulate_L0(
        spectrograph="BSPEC",
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band="J",
        wavesol=None,
        fibers={1: "science", 2: "sky"},
        include_sky=True,
    )

    products = run_e2e_sim_stellar_rv(
        model_L0,
        stage2_params={"stellar_rv": {"mask": make_line_mask_from_template(TEMPLATE)}},
        save_result=False,
    )

    # An L0 runs Stage 1 and Stage 2, and the L2 holds the RV of fiber 1.
    assert set(products) == {"L1", "L2"}
    assert isinstance(products["L1"], datamodels.L1Model)
    assert isinstance(products["L2"], datamodels.L2Model)
    assert np.isfinite(products["L2"].rvccfavg_fib1["RV"][0])
