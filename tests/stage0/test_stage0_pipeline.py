"""Tests for ``Stage0Pipeline`` end-to-end on synthetic ramps."""

import numpy as np

from hispecdrp import Stage0Pipeline
from hispecdrp.datamodels.dqflags import DQ_FLAGS
from hispecdrp.simulations.simulate_cals import make_stage0_cals
from tests.test_utils import make_ramp_model


def test_stage0_pipeline():
    """Checks that the stage 0 pipeline turns a noiseless ramp with a nonlinearity, a dark current and a jump into the injected rate, and that a row flagged DO_NOT_USE in the DQ cal stays flagged. The reference pixel correction is skipped."""
    np.random.seed(12345)

    # --- Define parameters for the simulated ramp ---
    max_slope = 50  # e-/s
    readtime = 1.7  # seconds
    Nreads = 10
    read_noise = 20.0
    gain = 1.0
    bias = 1000.0
    dark_current = 10.0  # e-/s
    kTC_noise = 1.0
    Nrows, Ncols = 10, 10

    # --- Non-linearity and its inverse polynomial coefficients ---

    # Create an ideal ramp
    ideal_ramp = np.linspace(0, 1.5 * np.iinfo(np.uint16).max, 1001, endpoint=True)

    # Polynomial coeffs such that read_out = P(read_true)
    nonlin_coeffs_inject = np.array([-1e-6, 1, 0])  # c2, c1, c0
    ramp_nonlinear = np.polyval(nonlin_coeffs_inject, ideal_ramp)

    # Polynomial coeffs such that read_true = P(read_out)
    nonlin_coeffs_correct = np.polyfit(ramp_nonlinear, ideal_ramp, 5)

    cals = make_stage0_cals(
        register=False,
        shape=(Nrows, Ncols),
        nonlin_coeffs=nonlin_coeffs_correct,
        read_noise=read_noise,
        gain=gain,
        bias=bias,
        kTC_noise=kTC_noise,
        dark_current=dark_current,
        flat_level=1.0,
    )

    # Set one row to bad
    cals["dq"].dq[5, :] |= DQ_FLAGS["DO_NOT_USE"]

    # --- Create a fake UTR cube ---
    electron_rate_map = np.linspace(0, max_slope, Ncols, dtype=np.float32)[None, :] * np.ones(
        (Nrows, 1),
        dtype=np.float32,
    )

    ramp_model = make_ramp_model(
        source=electron_rate_map,
        gain=gain,
        bias=1000,
        kTC_noise=kTC_noise,
        nonlin_coeffs=nonlin_coeffs_inject,
        dark=dark_current,
        flat=1.0,
        n_reads=Nreads,
        readtime=readtime,
        poisson_noise=False,
        read_noise=0,
        convert_to_uint16=False,
        clip_ramps=True,
    )

    # Add a jump of 1000 DN from read 4 on in the left half of the columns.
    ramp_model.data[4:, :, : Ncols // 2] += 1000

    # Setup and call the stage 0 pipeline
    primitives = {
        "dq_init": {
            "dq": cals["dq"],
        },
        "saturation_check": {
            "saturation": cals["saturation"],
        },
        "bias_sub": {
            "bias": cals["bias"],
        },
        "nonlin_corr": {
            "nonlin": cals["nonlin"],
        },
        "jump_detec": {
            "rn": cals["rn"],
            "gain": cals["gain"],
        },
        "ramp_fit": {
            "rn": cals["rn"],
            "gain": cals["gain"],
        },
        "dark_sub": {
            "dark": cals["dark"],
        },
        "gain_corr": {
            "gain": cals["gain"],
        },
        "detflat_corr": {
            "detflat": cals["detflat"],
        },
    }
    model_result = Stage0Pipeline.call(ramp_model, primitives=primitives, save_result=False)

    # The row flagged in the DQ cal is still DO_NOT_USE in the L0 output.
    assert np.all(model_result.dq[5] & DQ_FLAGS["DO_NOT_USE"])

    where_good = (model_result.dq & DQ_FLAGS["DO_NOT_USE"]) == 0
    np.testing.assert_allclose(
        model_result.rate[where_good],
        electron_rate_map[where_good],
        rtol=1e-6,
        atol=1,
    )
