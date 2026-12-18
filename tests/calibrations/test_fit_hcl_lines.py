"""Tests of ``FitHCLLinesPrimitive`` on a simulated HCL L1."""

import numpy as np

from hispecdrp import datamodels
from hispecdrp.primitives.blaze_correction.blaze_correction_primitive import (
    BlazeCorrectionPrimitive,
)
from hispecdrp.primitives.line_fitting.fit_hcl_lines_primitive import FitHCLLinesPrimitive
from hispecdrp.simulations.simulate_level1 import simulate_L1


# The smallest fraction of the fitted HCL lines left unflagged (LINE_DQ == 0), and the smallest
# number of unflagged lines in each order. Measured on 2026-12-15: 90.1% (2412 of 2677), and 13 to
# 90 per order.
MIN_UNFLAGGED_FRACTION = 0.9
MIN_UNFLAGGED_PER_ORDER = 10


def test_fit_hcl_lines(zemax_cals):
    """Checks that at least 90% of the HCL lines fitted in a simulated BSPEC L1 are unflagged, with
    at least 10 unflagged lines in every order."""

    # An HCL-only L1 in fiber 2 whose brightest pixel has an SNR of 200, on the Zemax wavesol and
    # LSF, blaze corrected with the fiberflat of the simulation. The lines are placed with its
    # wave_fib2.
    cals = zemax_cals["BSPEC"]
    l1, sim_cals = simulate_L1(
        spectrograph="BSPEC",
        fibers={2: "hcl"},
        max_snr=200,
        wavesol=cals["zemax_wavesol"],
        lsf=cals["lsf"],
        seed=0,
    )
    l2 = BlazeCorrectionPrimitive.call(
        l1,
        fiberflat=sim_cals["fiberflat"],
        do_fibers=[2],
        save_result=False,
    )
    output = FitHCLLinesPrimitive.call(l2, do_fibers=[2], save_result=False)

    assert isinstance(output, datamodels.HCLFitParamsModel)
    table = output.hcl_fitparams_fib2
    unflagged = table["LINE_DQ"] == 0
    assert np.mean(unflagged) >= MIN_UNFLAGGED_FRACTION
    for order in l2.orders:
        n_unflagged = np.sum(unflagged & (table["ORDER"] == order))
        assert n_unflagged >= MIN_UNFLAGGED_PER_ORDER, (
            f"Order {order}: {n_unflagged} unflagged lines"
        )
