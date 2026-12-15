"""Fast unit tests for CCF velocity-grid helpers."""

from __future__ import annotations

import numpy as np
import pytest

from hispecdrp.primitives.utils.ccf.ccf_utils import (
    _make_velocity_grid,
    dv_per_pixel_m_s,
)


def test_make_velocity_grid():
    grid = _make_velocity_grid(-100.0, 100.0, 50.0)
    np.testing.assert_allclose(grid, [-100.0, -50.0, 0.0, 50.0, 100.0])


def test_dv_per_pixel_m_s_scale_and_invalid():
    # λ=1.0 µm → order≈147 → Δv = c / (147 * 4096)
    c = 299_792_458.0
    expected = c / (147.0 * 4096.0)
    assert dv_per_pixel_m_s(1.0) == pytest.approx(expected, rel=1e-12)
    assert np.isnan(dv_per_pixel_m_s(0.0))
    assert np.isnan(dv_per_pixel_m_s(np.nan))
