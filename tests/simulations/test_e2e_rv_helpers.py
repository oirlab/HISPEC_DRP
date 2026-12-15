"""Smoke tests for E2E RV simulation helpers."""

from __future__ import annotations

import pytest

pytest.skip("Obsolete: uses the E2E simulation code removed on 2026-12-11.", allow_module_level=True)

from hispecdrp.simulations.e2e_pipeline import (
    DEFAULT_E2E_RV_SIM_EXTRACTION_APERTURE,
    stellar_rv_kwargs_for_e2e_sim,
)
from hispecdrp.utils.line_mask_utils import CCFOPT_SINGLE_LINE_STELLAR_RV_KW


def test_stellar_rv_kwargs_for_e2e_sim_defaults():
    mask = "/tmp/fake.mask.fits"
    kw = stellar_rv_kwargs_for_e2e_sim(1.0, mask, fibers=[2])
    ccfopt = CCFOPT_SINGLE_LINE_STELLAR_RV_KW
    assert kw["algorithm"] == "line_mask"
    assert kw["mask"] == mask
    assert kw["ccf_input_velocity"] == 1000.0
    assert kw["do_fibers"] == ["2"]
    assert kw["chunk_width_vel"] == "LBL"
    assert kw["vel_half_window"] == float(ccfopt["v_half_window_m_s"])
    assert kw["vel_step"] == float(ccfopt["v_step_m_s"])
    assert kw["vel_bc"] == 0.0


def test_default_e2e_rv_sim_extraction_aperture_matches_notebook():
    assert DEFAULT_E2E_RV_SIM_EXTRACTION_APERTURE == 8.0
