"""Tests for ``ProcessDarksPipeline`` and ``MakeMasterDarkPrimitive``."""

import numpy as np

from hispecdrp import ProcessDarksPipeline, datamodels
from hispecdrp.primitives.dark_subtraction.master_dark_primitive import MakeMasterDarkPrimitive
from hispecdrp.simulations.simulate_cals import make_stage0_cals
from hispecdrp.simulations.simulate_ramp import make_ramp_from_rate_map


def test_process_darks_pipeline():
    np.random.seed(12345)

    # --- Define parameters for the simulated ramp ---
    max_cores = 1
    max_slope = 0  # e-/s
    readtime = 1.7  # seconds
    Nreads = 30
    Nfiles = 10  # number of simulated files to create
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
            poisson_noise=True,
        )

        ramp_model.meta.filename = f"simulated_ramp_{k}.fits"

        ramp_model_sequence.append(ramp_model)

    # --- Specify the primitive arguments here ---
    primitives = {
        "dq_init": {
            "dq": cals["dq"],
            "max_cores": max_cores,
        },
        "make_bias": {
            "run": False,
        },
        "register_bias_cal": {
            "run": False,
        },
        "saturation_check": {
            "saturation": cals["saturation"],
            "max_cores": max_cores,
        },
        "bias_sub": {
            "bias": cals["bias"],
            "max_cores": max_cores,
        },
        "nonlin_corr": {
            "nonlin": cals["nonlin"],
            "max_cores": max_cores,
        },
        "jump_detec": {
            "gain": cals["gain"],
            "rn": cals["rn"],
            "method": "tpd",
            "max_cores": max_cores,
            "rejection_threshold": 40.0,
        },
        "make_rn": {
            "gain": cals["gain"],
            "rn_init": cals["rn"],
            "max_cores": max_cores,
            "mode": "per_pixel",  # 'full_detector', 'per_pixel'
            "method": "both",
            "init_delta_RNs": np.linspace(-2, 2, 100),
            "quad_delta_RN": 0.5,
        },
        "ramp_fit": {
            "gain": cals["gain"],
            "rn": cals["rn"],
            "method": "jwst_likely",  # 'ols', 'mcds', 'cds', 'jwst_ols', 'jwst_likely'
            "max_cores": max_cores,
            "jwst_jump_detection": False,
            "jwst_jump_rejection_threshold": 4.0,
        },
        "register_dark_cal": {
            "run": False,
        },
        "dark_sub": {
            "run": False,
        },
        "gain_corr": {
            "run": False,
        },
        "detflat_corr": {
            "run": False,
        },
    }

    # Setup and call the stage 0 pipeline
    model_result = ProcessDarksPipeline.call(
        ramp_model_sequence,
        primitives=primitives,
        save_result=False,
    )

    # Residuals (rn - true rn), in DN
    rel_residuals = np.abs(model_result["rn"].rn - cals["rn"].rn) / model_result["rn"].rn_err
    assert np.sum(rel_residuals > 5) == 0
    # Check 1 sigma statistics
    confidence_level = np.sum(rel_residuals < 1) / np.size(rel_residuals)
    assert abs(confidence_level - 0.683) < 0.1

    # Residuals (dark rate - true dark rate), in DN/s
    rel_residuals = (
        np.abs(model_result["dark"].rate - cals["dark"].rate) / model_result["dark"].rate_err
    )
    assert np.sum(rel_residuals > 5) == 0
    # Check 1 sigma statistics
    confidence_level = np.sum(rel_residuals < 1) / np.size(rel_residuals)
    assert abs(confidence_level - 0.683) < 0.1


def test_make_master_dark_primitive():

    # --- Create dark map ---
    shape = (10, 10)  # size of the detector
    gain = 1  # e-/DN
    gain_map = np.full(shape, gain, dtype=np.float32)
    dark_map = np.ones(shape, dtype=np.float32)
    err_map = np.ones(shape, dtype=np.float32)
    dark_model1 = datamodels.DarkModel(
        rate=dark_map / gain_map,  # dark in DN/s
        rate_err=err_map,
        rate_var_rnoise=err_map,
        rate_var_poisson=err_map,
        dq=np.zeros_like(dark_map, dtype=np.uint32),
    )
    dark_model2 = dark_model1.copy()
    dark_model3 = dark_model1.copy()
    dark_model4 = dark_model1.copy()

    dark_list = [dark_model1, dark_model2, dark_model3, dark_model4]
    output_master_dark = MakeMasterDarkPrimitive.call(dark_list, save_result=False)

    assert output_master_dark.meta.master_cal
    np.testing.assert_array_equal(output_master_dark.rate, dark_map / gain_map)
    np.testing.assert_array_equal(
        output_master_dark.rate_err,
        err_map / np.sqrt(len(dark_list)),
    )  # error should reduce by sqrt(4)
