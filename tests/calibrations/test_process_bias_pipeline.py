"""Tests for ``ProcessBiasPipeline`` and ``MakeMasterBiasPrimitive``."""

import numpy as np

from hispecdrp import ProcessBiasPipeline, datamodels
from hispecdrp.primitives.bias_subtraction.master_bias_primitive import MakeMasterBiasPrimitive
from hispecdrp.simulations.simulate_cals import make_stage0_cals
from hispecdrp.simulations.simulate_ramp import make_ramp_from_rate_map


def test_process_bias_pipeline():
    np.random.seed(12345)

    # --- Define parameters for the simulated ramp ---
    max_slope = 200  # e-/s
    readtime = 1.7  # seconds
    Nreads = 1
    Nfiles = 100  # number of simulated files to create
    shape = (10, 10)  # size of the detector
    read_noise = 8.5  # e-
    gain = 3.0  # e-/DN
    bias = 1000.0  # e-
    kTC_noise = 50.0  # e-
    dark_current = 5.0  # e-/s

    # --- Non-linearity and its inverse polynomial coefficients ---

    # Create an ideal ramp
    ideal_ramp = np.linspace(0, 1.5 * np.iinfo(np.uint16).max, 1001, endpoint=True)

    # Polynomial coeffs such that read_out = P(read_true)
    nonlin_coeffs_inject = np.array([1, 0])  # c1, c0
    ramp_nonlinear = np.polyval(nonlin_coeffs_inject, ideal_ramp)

    # Polynomial coeffs such that read_true = P(read_out)
    nonlin_coeffs_correct = np.polyfit(ramp_nonlinear, ideal_ramp, 5)

    cals = make_stage0_cals(
        register=False,
        shape=shape,
        nonlin_coeffs=nonlin_coeffs_correct,
        read_noise=read_noise,
        gain=gain,
        bias=bias,
        kTC_noise=kTC_noise,
        dark_current=dark_current,
        flat_level=1.0,
    )

    # --- Create a fake UTR cube ---
    electron_rate_map = np.full(shape, max_slope, dtype=np.float32)
    ramp_model_sequence = []
    for k in range(Nfiles):
        ramp_model = make_ramp_from_rate_map(
            rate=electron_rate_map,
            n_reads=Nreads,
            readtime=readtime,
            gain=cals["gain"].gain,
            flat=cals["detflat"].flat,
            bias=cals["bias"].bias,
            ktc_noise=cals["bias"].ktc,
            dark=cals["dark"].rate,
            read_noise=cals["rn"].rn,
            nonlin_coeffs=nonlin_coeffs_inject,
            poisson_noise=False,
        )
        ramp_model.meta.filename = f"simulated_ramp_{k}.fits"

        ramp_model_sequence.append(ramp_model)

    # --- Specify the primitive arguments here ---
    primitives = {
        "dq_init": {
            "dq": cals["dq"],
        },
    }

    # Setup and call the stage 0 pipeline
    model_result = ProcessBiasPipeline.call(
        ramp_model_sequence,
        primitives=primitives,
        save_result=False,
    )

    # Residuals (bias - true bias), in DN
    residuals_bias = np.abs(model_result["bias"].bias - cals["bias"].bias)
    assert np.sum(residuals_bias > 10) == 0

    # Residuals (kTC - true kTC), in DN
    residuals_kTC = np.abs(model_result["bias"].ktc - cals["bias"].ktc)
    assert np.sum(residuals_kTC > 5) == 0


def test_make_master_bias_primitive():

    # --- Create bias map ---
    shape = (10, 10)  # size of the detector
    gain = 1  # e-/DN
    gain_map = np.full(shape, gain, dtype=np.float32)
    bias = 1000  # e-
    bias_map = np.full(shape, bias, dtype=np.float32)
    kTC_noise = 50  # e-
    kTC_noise_map = np.full(shape, kTC_noise, dtype=np.float32)
    bias_model1 = datamodels.BiasModel(
        bias=bias_map / gain_map,  # bias in DN
        ktc=kTC_noise_map / gain_map,  # kTC in DN
        dq=np.zeros_like(bias_map, dtype=np.uint32),
    )
    bias_model2 = bias_model1.copy()
    bias_model3 = bias_model1.copy()
    bias_model4 = bias_model1.copy()

    bias_list = [bias_model1, bias_model2, bias_model3, bias_model4]
    output_master_bias = MakeMasterBiasPrimitive.call(bias_list, save_result=False)

    assert output_master_bias.meta.master_cal
    np.testing.assert_array_equal(output_master_bias.bias, bias_map / gain_map)
    np.testing.assert_array_equal(output_master_bias.kTC, kTC_noise_map)
