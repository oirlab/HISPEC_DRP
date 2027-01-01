"""Tests of ``FitEtalonLinesPrimitive`` on a simulated etalon L1."""

import numpy as np
import scipy.constants

from hispecdrp import datamodels
from hispecdrp.primitives.blaze_correction.blaze_correction_primitive import (
    BlazeCorrectionPrimitive,
)
from hispecdrp.primitives.line_fitting.fit_etalon_lines_primitive import FitEtalonLinesPrimitive
from hispecdrp.simulations.simulate_level1 import simulate_L1


def test_fit_etalon_lines(zemax_cals):
    """Checks that the number of etalon lines fitted in each order of a simulated BSPEC L1 is within
    2 of the number of free spectral ranges (30 GHz) the order spans."""

    # An etalon-only L1 in fiber 3 with a peak SNR of 200, on the Zemax wavesol and LSF, blaze
    # corrected with the fiberflat of the simulation.
    cals = zemax_cals["BSPEC"]
    l1, sim_cals = simulate_L1(
        spectrograph="BSPEC",
        fibers={3: "etalon"},
        max_snr=200,
        wavesol=cals["zemax_wavesol"],
        lsf=cals["lsf"],
        seed=0,
    )
    l2 = BlazeCorrectionPrimitive.call(
        l1,
        fiberflat=sim_cals["fiberflat"],
        do_fibers=[3],
        save_result=False,
    )
    output = FitEtalonLinesPrimitive.call(l2, fsr_estimate=30, do_fibers=[3], save_result=False)

    assert isinstance(output, datamodels.L2Model)
    table = output.etalon_fitparams_fib3
    fsr = 30e9
    for i, order in enumerate(l2.orders):
        good = l2.spec_dq_fib3[i] == 0
        wave_m = l2.wave_fib3[i][good] * 1e-6
        expected_count = (scipy.constants.c / wave_m.min() - scipy.constants.c / wave_m.max()) / fsr
        n_fitted = np.sum(table["ORDER"] == order)
        assert abs(n_fitted - expected_count) <= 2, (
            f"Order {order}: {n_fitted} lines fitted, {expected_count:.1f} expected"
        )
