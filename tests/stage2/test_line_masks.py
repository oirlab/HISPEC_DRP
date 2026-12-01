"""Tests for ``hispecdrp.primitives.utils.line_masks``."""

import numpy as np
import scipy.constants
from astropy.table import Table

from hispecdrp.primitives.utils.line_masks import (
    LineMask,
    correct_line_mask_rvbias,
    filter_blended_lines,
    find_lines,
    plot_line_mask,
)

C = scipy.constants.c


def test_find_lines():
    """Every line bottom is found at its center and depth, including shallow lines and both lines of a blend."""
    wave = np.exp(np.arange(np.log(1.0), np.log(1.01), 100.0 / C))
    continuum = 1.0 + 0.5 * (wave - 1.0)
    sigma = 1.5e3 / C
    expected_centers = np.array([1.002, 1.004, 1.006, 1.006 * (1 + 10.0e3 / C)])
    expected_depths = np.array([0.5, 0.05, 0.4, 0.3])
    profile = np.ones_like(wave)
    for center, depth in zip(expected_centers, expected_depths):
        profile -= depth * np.exp(-0.5 * (np.log(wave / center) / sigma) ** 2)

    centers, depths = find_lines(wave, continuum * profile)

    assert len(centers) == 4
    # The blended pair pulls its two bottoms slightly toward each other.
    np.testing.assert_allclose(C * (centers - expected_centers) / expected_centers, 0.0, atol=50.0)
    np.testing.assert_allclose(depths, expected_depths, atol=0.01)


def test_filter_blended_lines():
    """A line is rejected when a neighbor, even one too shallow to be used, is deeper than 10% of it, or when it is too shallow, and the rows of one line in several orders are one line."""
    line_mask = LineMask(
        [1.002, 1.002, 1.006, 1.006 * (1 + 7.0e3 / C), 1.008],
        [0.5, 0.5, 0.4, 0.08, 0.05],
        rv_bias=np.zeros(5),
        wave_bias=np.zeros(5),
        orders=[120, 121, 121, 121, 121],
        fibers=np.ones(5),
    )

    kept = filter_blended_lines(line_mask, min_separation=10.0e3, max_blend_ratio=0.1, min_depth=0.1)

    np.testing.assert_array_equal(kept.centers, [1.002, 1.002])
    np.testing.assert_array_equal(kept.orders, [120, 121])


def test_plot_line_mask():
    """The template is plotted divided by its continuum, and the lines the CCF filter keeps and rejects are plotted apart."""
    wave = np.exp(np.arange(np.log(1.0), np.log(1.01), 100.0 / C))
    continuum = 1.0 + 0.5 * (wave - 1.0)
    sigma = 1.5e3 / C
    profile = np.ones_like(wave)
    for center, depth in zip([1.002, 1.004, 1.006, 1.006 * (1 + 10.0e3 / C)], [0.5, 0.05, 0.4, 0.3]):
        profile -= depth * np.exp(-0.5 * (np.log(wave / center) / sigma) ** 2)
    flux = continuum * profile
    line_mask = LineMask(*find_lines(wave, flux))

    fig = plot_line_mask(line_mask, wave, flux, mask_blend_separation=10.0, mask_max_blend_ratio=0.1, mask_min_depth=0.1)

    template, _, kept_bottoms, _, rejected_bottoms = fig.data
    np.testing.assert_allclose(np.max(template.y), 1.0, atol=1e-6)
    # The 1.004 line is too shallow, and the pair near 1.006 blend each other.
    np.testing.assert_allclose(kept_bottoms.x, [1.002], atol=1e-6)
    np.testing.assert_allclose(rejected_bottoms.x, [1.004, 1.006, 1.006 * (1 + 10.0e3 / C)], atol=1e-6)
    np.testing.assert_allclose(kept_bottoms.y, [0.5], atol=0.01)


def test_line_mask_save_load_and_index(tmp_path):
    """An optimized mask survives a save and load, an integer index gives one row as a dict, and the CCF lines of an order are that order's rows moved by their wavelength bias."""
    line_mask = LineMask(
        [1.0, 1.0, 1.1],
        [0.2, 0.2, 0.3],
        rv_bias=[10.0, 40.0, -5.0],
        wave_bias=[1.0 * 10.0 / C, 1.0 * 40.0 / C, -1.1 * 5.0 / C],
        orders=[120, 121, 121],
        fibers=[1, 1, 1],
        metadata={"min_separation_m_s": 10.0e3},
    )
    path = tmp_path / "test.mask.fits"
    line_mask.save(path)

    loaded = LineMask.load(path)

    assert loaded.optimized
    assert loaded.metadata == {"min_separation_m_s": 10.0e3}
    np.testing.assert_array_equal(loaded.wave_bias, line_mask.wave_bias)
    assert loaded[1] == {"center": 1.0, "weight": 0.2, "rv_bias": 40.0, "wave_bias": 40.0 / C, "order": 121, "fiber": 1}
    order_lines = loaded.get_order_lines(121, "1")
    assert not order_lines.optimized
    np.testing.assert_array_equal(order_lines.centers, [1.0 + 40.0 / C, 1.1 - 1.1 * 5.0 / C])
    np.testing.assert_array_equal(order_lines.weights, [0.2, 0.3])


def test_correct_line_mask_rvbias():
    """The first correction gives one row per line and order with the measured RV as its bias, and the second adds the RVs measured at the moved lines."""
    line_mask = LineMask([1.0, 1.1, 1.2], [0.2, 0.3, 0.5])
    rvccf = Table({
        "WAVELENGTH": [1.0, 1.0, 1.1, 1.2],
        "ORDER": [120, 121, 120, 121],
        "RV": [10.0, 40.0, 1000.0, np.nan],
        "RV_ERR": [1.0, 2.0, 1.0, 1.0],
    })

    corrected = correct_line_mask_rvbias(line_mask, rvccf, fiber=1)

    # Line 1 has too large a bias and line 2 has no RV, so only line 0 is kept, once per order.
    np.testing.assert_array_equal(corrected.centers, [1.0, 1.0])
    np.testing.assert_array_equal(corrected.weights, [0.2, 0.2])
    np.testing.assert_array_equal(corrected.orders, [120, 121])
    np.testing.assert_array_equal(corrected.fibers, [1, 1])
    np.testing.assert_array_equal(corrected.rv_bias, [10.0, 40.0])
    np.testing.assert_allclose(corrected.wave_bias, [10.0 / C, 40.0 / C], rtol=1e-15)

    # The second pass measures the lines where the CCF put them, at center + wavelength bias.
    rvccf = Table({
        "WAVELENGTH": [1.0 + 10.0 / C, 1.0 + 40.0 / C],
        "ORDER": [120, 121],
        "RV": [2.0, -3.0],
        "RV_ERR": [1.0, 1.0],
    })

    corrected = correct_line_mask_rvbias(corrected, rvccf, fiber=1)

    np.testing.assert_array_equal(corrected.centers, [1.0, 1.0])
    np.testing.assert_array_equal(corrected.rv_bias, [12.0, 37.0])
    np.testing.assert_allclose(corrected.wave_bias, [12.0 / C, 37.0 / C], rtol=1e-15)
