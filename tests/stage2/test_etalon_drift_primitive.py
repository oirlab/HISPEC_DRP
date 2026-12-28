"""Tests for ``CalculateEtalonDriftCorrectionPrimitive``."""

import numpy as np

from hispecdrp import datamodels
from hispecdrp.primitives.line_fitting.fit_etalon_lines_primitive import FitEtalonLinesPrimitive
from hispecdrp.primitives.wavesol.drift_correction_primitive import (
    CalculateEtalonDriftCorrectionPrimitive,
)
from hispecdrp.simulations.simulate_level1 import simulate_L1


def test_calculate_etalon_drift_primitive(zemax_cals):
    """Checks that the drift measured between two simulated BSPEC etalon spectra, the second drifted
    by 10 m/s, is 10 m/s in every order."""

    # Two etalon-only L1s with a peak SNR of 200, one without drift and one drifted by 10 m/s,
    # rendered without the blaze or throughput with the Zemax wavesol and LSF of the Zemax cals.
    cals = zemax_cals["BSPEC"]
    l1_ref, _ = simulate_L1(
        spectrograph="BSPEC",
        fibers={3: "etalon"},
        drift_etalon=0.0,
        max_snr=200,
        wavesol=cals["zemax_wavesol"],
        lsf=cals["lsf"],
        include_blaze=False,
        include_throughput=False,
        seed=1,
    )
    l1_drift, _ = simulate_L1(
        spectrograph="BSPEC",
        fibers={3: "etalon"},
        drift_etalon=10.0,
        max_snr=200,
        wavesol=cals["zemax_wavesol"],
        lsf=cals["lsf"],
        include_blaze=False,
        include_throughput=False,
        seed=2,
    )

    # Fit the etalon lines of both, and make the reference etalon from the undrifted one.
    fit_ref = FitEtalonLinesPrimitive.call(
        l1_ref,
        fsr_estimate=30,
        do_fibers=[3],
        save_result=False,
    )
    fit_drift = FitEtalonLinesPrimitive.call(
        l1_drift,
        fsr_estimate=30,
        do_fibers=[3],
        save_result=False,
    )
    ref_etalon = datamodels.ReferenceEtalonModel(meta={"spectrograph": "BSPEC"})
    ref_etalon.etalon_fitparams_fib3 = fit_ref.etalon_fitparams_fib3

    output = CalculateEtalonDriftCorrectionPrimitive.call(
        fit_drift,
        ref_etalon=ref_etalon,
        do_fibers=[3],
        save_result=False,
    )

    # Every order measures a drift within 5 times its error of 10 m/s.
    drift_table = output.drift_fib3
    np.testing.assert_array_equal(drift_table["ORDER"], np.arange(110, 149))
    assert np.all(np.abs(drift_table["DRIFT_VEL"] - 10.0) < 5 * drift_table["DRIFT_ERR_VEL"])
