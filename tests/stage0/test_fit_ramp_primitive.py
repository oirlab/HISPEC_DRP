"""Tests for ``FitRampPrimitive``."""

import numpy as np
import pytest

from hispecdrp import FitRampPrimitive
from hispecdrp.datamodels.dqflags import DQ_FLAGS
from hispecdrp.simulations.simulate_cals import make_stage0_cals
from tests.test_utils import make_ramp_model


Nrows, Ncols = 100, 100
gain = 3.0  # e-/DN
read_noise = 8.5  # e-


@pytest.fixture(scope="module")
def cals():
    """Returns the gain and read-noise cals, which are made once and shared by the tests in this module."""
    return make_stage0_cals(
        register=False,
        shape=(Nrows, Ncols),
        read_noise=read_noise,
        gain=gain,
        bias=None,
        dark_current=None,
        flat_level=None,
    )


def test_fit_ramp_primitive_readnoise_dominated(cals):
    """Checks that cython_likely fits empty ramps with read noise only: the rates scatter about zero as the errors say, the read-noise variance matches OLS theory, and the rates are signed, not floored at zero."""
    np.random.seed(12345)

    electron_rate_map = np.zeros((Nrows, Ncols), dtype=np.float32)
    true_rate = electron_rate_map / gain  # DN/s

    ramp_model = make_ramp_model(
        source=electron_rate_map,
        gain=gain,
        bias=1000,
        kTC_noise=50.0,
        nonlin_coeffs=None,
        n_reads=30,
        readtime=1.7,
        poisson_noise=False,
        read_noise=read_noise,
        convert_to_uint16=False,
        clip_ramps=True,
    )

    model_result = FitRampPrimitive.call(
        ramp_model,
        method="cython_likely",
        gain=cals["gain"],
        rn=cals["rn"],
        save_result=False,
    )

    where_good = (model_result.dq & DQ_FLAGS["DO_NOT_USE"]) == 0
    rel_residuals = (
        np.abs(model_result.rate[where_good] - true_rate[where_good])
        / model_result.rate_err[where_good]
    )
    assert np.sum(rel_residuals > 10) == 0

    # Check 1 sigma statistics
    confidence_level = np.sum(rel_residuals < 1) / np.size(rel_residuals)
    assert abs(confidence_level - 0.683) < 0.15

    # The read-noise variance of the rate is that of an OLS fit with the single-read read noise.
    times = ramp_model.get_delta_readtimes()
    var_ols = (read_noise / gain) ** 2 / np.sum((times - times.mean()) ** 2)
    assert abs(np.median(model_result.rate_var_rnoise) / var_ols - 1.0) < 0.05

    assert np.mean(model_result.rate < 0) > 0.35
    assert np.mean(model_result.rate == 0) < 0.01


def test_fit_ramp_primitive_photon_dominated(cals):
    """Checks that cython_likely fits bright ramps with photon noise: the rates match the truth as the errors say."""
    np.random.seed(12345)

    electron_rate_map = np.full((Nrows, Ncols), 2000, dtype=np.float32)
    true_rate = electron_rate_map / gain  # DN/s

    ramp_model = make_ramp_model(
        source=electron_rate_map,
        gain=gain,
        bias=1000,
        kTC_noise=50.0,
        nonlin_coeffs=None,
        n_reads=30,
        readtime=1.7,
        poisson_noise=True,
        read_noise=read_noise,
        convert_to_uint16=False,
        clip_ramps=True,
    )

    model_result = FitRampPrimitive.call(
        ramp_model,
        method="cython_likely",
        gain=cals["gain"],
        rn=cals["rn"],
        save_result=False,
    )

    where_good = (model_result.dq & DQ_FLAGS["DO_NOT_USE"]) == 0
    rel_residuals = (
        np.abs(model_result.rate[where_good] - true_rate[where_good])
        / model_result.rate_err[where_good]
    )
    assert np.sum(rel_residuals > 10) == 0

    # Check 1 sigma statistics
    confidence_level = np.sum(rel_residuals < 1) / np.size(rel_residuals)
    assert abs(confidence_level - 0.683) < 0.05


def test_fit_ramp_algorithms(cals):
    """Checks that every method fits a short bright ramp with no rate more than 10 sigma from the truth."""
    np.random.seed(12345)

    electron_rate_map = np.full((Nrows, Ncols), 2000, dtype=np.float32)
    true_rate = electron_rate_map / gain  # DN/s

    ramp_model = make_ramp_model(
        source=electron_rate_map,
        gain=gain,
        bias=1000,
        kTC_noise=50.0,
        nonlin_coeffs=None,
        n_reads=5,
        readtime=1.7,
        poisson_noise=True,
        read_noise=read_noise,
        convert_to_uint16=False,
        clip_ramps=True,
    )

    methods = ["ols", "mcds", "cds", "jwst_fixsen", "jwst_likely", "cython_likely"]
    for method in methods:
        model_result = FitRampPrimitive.call(
            ramp_model.copy(),
            method=method,
            gain=cals["gain"],
            rn=cals["rn"],
            save_result=False,
        )

        where_good = (model_result.dq & DQ_FLAGS["DO_NOT_USE"]) == 0
        rel_residuals = (
            np.abs(model_result.rate[where_good] - true_rate[where_good])
            / model_result.rate_err[where_good]
        )
        assert np.sum(rel_residuals > 10) == 0, method
