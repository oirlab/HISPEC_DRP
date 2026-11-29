"""Tests for ``hispecdrp.primitives.utils.line_masks``."""

import astropy.units as u
import numpy as np
import scipy.constants
from astropy.table import Table

from hispecdrp.primitives.utils.line_masks import correct_line_mask_rvbias, find_lines
from hispecdrp.utils.line_mask_utils import MaskLines

C = scipy.constants.c


def test_find_lines():
    """Isolated lines are found at their centers and depths, shallow and saturated lines are dropped, and only the deepest line of a blend is kept."""
    wave = np.exp(np.arange(np.log(1.0), np.log(1.01), 100.0 / C))
    continuum = 1.0 + 0.5 * (wave - 1.0)
    sigma = 1.5e3 / C
    profile = np.ones_like(wave)
    profile -= 0.5 * np.exp(-0.5 * (np.log(wave / 1.002) / sigma) ** 2)
    profile -= 0.3 * np.exp(-0.5 * (np.log(wave / 1.004) / sigma) ** 2)
    profile -= 0.05 * np.exp(-0.5 * (np.log(wave / 1.006) / sigma) ** 2)
    profile -= 0.4 * np.exp(-0.5 * (np.log(wave / 1.008) / sigma) ** 2)
    profile -= 0.6 * np.exp(-0.5 * (np.log(wave / (1.008 * (1 + 7.0e3 / C))) / sigma) ** 2)
    profile -= 1.0 * np.exp(-0.5 * (np.log(wave / 1.009) / sigma) ** 2)

    centers, depths = find_lines(wave, continuum * profile)

    expected_centers = np.array([1.002, 1.004, 1.008 * (1 + 7.0e3 / C)])
    assert len(centers) == 3
    np.testing.assert_allclose(C * (centers[:2] - expected_centers[:2]) / expected_centers[:2], 0.0, atol=0.1)
    np.testing.assert_allclose(depths[:2], [0.5, 0.3], atol=0.01)
    # The blended pair keeps the deeper line, pulled a little toward its neighbor.
    assert abs(C * (centers[2] - expected_centers[2]) / expected_centers[2]) < 1.0e3
    assert depths[2] > 0.6


def test_correct_line_mask_rvbias():
    """Each line moves by the inverse-variance mean RV of its orders, and lines with large or no biases are dropped."""
    centers = np.array([1.0, 1.1, 1.2])
    half_width = centers * 2.0e3 / C
    line_mask = MaskLines.from_tophat_segment_edges_um(centers - half_width, centers + half_width, np.array([0.2, 0.3, 0.5]))
    rvccf = Table({
        "WAVELENGTH": [1.0, 1.0, 1.1, 1.0],
        "RV": [10.0, 40.0, 1000.0, np.nan],
        "RV_ERR": [1.0, 2.0, 1.0, 1.0],
    })

    corrected = correct_line_mask_rvbias(line_mask, rvccf)

    # Line 0 has RVs 10 and 40 m/s with errors 1 and 2, so its bias is (10 + 40 / 4) / (1 + 1 / 4) = 16 m/s.
    shift = 1 + 16.0 / C
    np.testing.assert_allclose(corrected.line_lambda_um, [1.0 * shift], rtol=1e-15)
    np.testing.assert_allclose(corrected.line_left_edge.to_value(u.micron), (1.0 - half_width[0]) * shift, rtol=1e-15)
    np.testing.assert_allclose(corrected.line_right_edge.to_value(u.micron), (1.0 + half_width[0]) * shift, rtol=1e-15)
    np.testing.assert_allclose(corrected.weight, [1.0])
