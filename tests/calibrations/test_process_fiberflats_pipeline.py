"""Tests for ``ProcessFiberflatsPipeline``."""

import numpy as np
import pytest

from hispecdrp import ProcessFiberflatsPipeline, datamodels
from hispecdrp.simulations.simulate_cals import make_fiberflat_L0


@pytest.mark.slow
def test_process_fiberflats_pipeline(zemax_cals):

    # Simulated BSPEC fiberflat in fiber 1 only, which keeps the trace fit (most of the run time) short
    spectrograph = "BSPEC"
    cals = zemax_cals[spectrograph]
    do_fibers = [1]
    ff_models = [make_fiberflat_L0(spectrograph, fiber) for fiber in do_fibers]

    primitives = {
        "register_tracepos_cal": {
            "run": False,
        },
        "register_traceprof_cal": {
            "run": False,
        },
        "register_fiberflat_cal": {
            "run": False,
        },
        "spec_extract": {
            "do_fibers": do_fibers,
        },
        "set_wavesol": {
            "wavesol": cals["zemax_wavesol"],
            "do_fibers": do_fibers,
        },
    }

    ff_results = ProcessFiberflatsPipeline.call(
        ff_models,
        primitives=primitives,
        save_result=False,
        use_derived_trace_cals=True,
    )

    assert isinstance(ff_results, dict)
    assert isinstance(ff_results["trace_pos"], datamodels.TracePosModel)
    assert isinstance(ff_results["trace_prof"], datamodels.TraceProfModel)
    assert isinstance(ff_results["fiberflat"], datamodels.FiberflatModel)

    # Test that the generated trace positions fall within the detector
    trace_pos = ff_results["trace_pos"]
    for fiber in do_fibers:
        assert np.all(trace_pos.pos[fiber] >= -0.5)
        assert np.all(trace_pos.pos[fiber] <= ff_models[0].rate.shape[1] - 0.5)

    # Test that the trace positions are within a pixel of the Zemax trace positions everywhere
    zemax_trace_pos = datamodels.open(cals["tracepos"])
    for fiber in do_fibers:
        diff = trace_pos.pos[fiber] - zemax_trace_pos.pos[fiber]
        assert np.all(np.isfinite(diff))
        assert np.all(np.abs(diff) < 1), (
            f"Fiber {fiber}: max |trace pos - Zemax| = {np.max(np.abs(diff)):.3f} pixels"
        )
