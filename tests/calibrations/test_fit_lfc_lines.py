"""Tests of ``FitLFCLinesPrimitive`` on a simulated LFC L1."""

import numpy as np

from hispecdrp import datamodels
from hispecdrp.primitives.blaze_correction.blaze_correction_primitive import (
    BlazeCorrectionPrimitive,
)
from hispecdrp.primitives.line_fitting.fit_lfc_lines_primitive import (
    FitLFCLinesPrimitive,
    gen_lfc_modes,
)
from hispecdrp.simulations.simulate_level1 import simulate_L1


def test_fit_lfc_lines(zemax_cals):
    """Checks that every LFC mode inside each order of a simulated BSPEC L1, except the first and
    last, is fitted."""

    # An LFC-only L1 in fiber 2 with a peak SNR of 200, on the Zemax wavesol and LSF, blaze
    # corrected with the fiberflat of the simulation. The lines are placed with its wave_fib2.
    cals = zemax_cals["BSPEC"]
    l1, sim_cals = simulate_L1(
        spectrograph="BSPEC",
        fibers={2: "lfc"},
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
    output = FitLFCLinesPrimitive.call(l2, do_fibers=[2], save_result=False)

    assert isinstance(output, datamodels.LFCFitParamsModel)
    table = output.lfc_fitparams_fib2
    for i, order in enumerate(l2.orders):
        good = l2.spec_dq_fib2[i] == 0
        wave = l2.wave_fib2[i][good]
        modes, _, _ = gen_lfc_modes(
            l2.meta.lfc_nu0,
            l2.meta.lfc_delta_nu,
            wave_min=wave.min(),
            wave_max=wave.max(),
        )
        n_fitted = np.sum(table["ORDER"] == order)
        assert n_fitted == len(modes) - 2, (
            f"Order {order}: {n_fitted} lines fitted of {len(modes) - 2}"
        )
