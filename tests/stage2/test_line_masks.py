"""Tests for ``hispecdrp.primitives.utils.ccf.line_masks``."""

from types import SimpleNamespace

import numpy as np
import scipy.constants
from astropy.table import Table

from hispecdrp.primitives.utils.ccf.line_masks import (
    LineMask,
    _drop_broad_lines,
    correct_line_mask_rvbias,
    filter_blended_lines,
    filter_lines,
    find_stellar_lines,
    plot_line_mask,
    restrict_mask_to_chunk,
)

C = scipy.constants.c


def test_find_stellar_lines():
    """Every line is found at its center and depth, including shallow lines, both lines of a blend, and a line on another line's wing that has no bottom of its own, and the bottom that wing line makes asymmetric gets a large asymmetry."""
    wave = np.exp(np.arange(np.log(1.0), np.log(1.01), 100.0 / C))
    continuum = 1.0 + 0.5 * (wave - 1.0)
    sigma = 1.5e3 / C
    profile = np.ones_like(wave)
    for center, depth in zip([1.002, 1.004, 1.006, 1.006 * (1 + 10.0e3 / C), 1.008], [0.5, 0.05, 0.4, 0.3, 0.5]):
        profile -= depth * np.exp(-0.5 * (np.log(wave / center) / sigma) ** 2)
    # A narrower line 3 km/s up the red wing of the 1.008 line, which only makes a shoulder.
    wing_line = 1.008 * (1 + 3.0e3 / C)
    profile -= 0.1 * np.exp(-0.5 * (np.log(wave / wing_line) / (1.0e3 / C)) ** 2)

    centers, depths, asymmetry = find_stellar_lines(wave, continuum * profile)

    assert len(centers) == 6
    # The blended pair pulls its two bottoms slightly toward each other. The 1.008 bottom sits a
    # little off its own center, toward the wing line.
    expected_bottoms = np.array([1.002, 1.004, 1.006, 1.006 * (1 + 10.0e3 / C)])
    np.testing.assert_allclose(C * (centers[:4] - expected_bottoms) / expected_bottoms, 0.0, atol=50.0)
    np.testing.assert_allclose(depths[:4], [0.5, 0.05, 0.4, 0.3], atol=0.01)
    # The wing line is found near its center, and its depth includes the wing it sits on.
    np.testing.assert_allclose(C * (centers[5] - wing_line) / wing_line, 0.0, atol=300.0)
    assert 0.1 < depths[5] < 0.2
    # The wing line makes the two sides of the 1.008 bottom differ, and a wing line has asymmetry 1.
    np.testing.assert_array_less(asymmetry[:4], 0.001)
    assert asymmetry[4] > 0.01
    assert asymmetry[5] == 1.0


def test_filter_blended_lines():
    """A line is rejected when a neighbor, even one too shallow or too asymmetric to be used, is deeper than 10% of it, or when it is too shallow or too asymmetric, and the rows of one line in several orders are one line."""
    line_mask = LineMask(
        [1.002, 1.002, 1.006, 1.006 * (1 + 7.0e3 / C), 1.008, 1.009],
        [0.5, 0.5, 0.4, 0.08, 0.05, 0.4],
        rv_bias=np.zeros(6),
        wave_bias=np.zeros(6),
        orders=[120, 121, 121, 121, 121, 121],
        fibers=np.ones(6),
        asymmetry=[0.0, 0.0, 0.05, 1.0, 0.0, 0.3],
    )

    kept = filter_blended_lines(line_mask, min_separation=10.0e3, max_blend_ratio=0.1, min_depth=0.1, max_asymmetry=0.1)

    # 1.006 is blended by an asymmetric neighbor, and the isolated, deep 1.009 is too asymmetric.
    np.testing.assert_array_equal(kept.centers, [1.002, 1.002])
    np.testing.assert_array_equal(kept.orders, [120, 121])


def test_filter_lines():
    """A line is dropped when it reaches the order's edge pixels or a bad pixel anywhere within the systemic RV plus or minus 31 km/s and the CCF half window, or when it is blended within the blend distance widened by twice the Gaia vsini."""
    # One order of 2000 pixels, 1 km/s each, with a bad pixel at pixel 920.
    wave = np.exp(np.arange(2000) * 1.0e3 / C)[None, :]
    dq = np.zeros(wave.shape, dtype=np.uint32)
    dq[0, 920] = 1
    model = SimpleNamespace(
        meta=SimpleNamespace(target_gaia_vbroad=5.0, target_gaia_rvsys=None),
        WAVE_FIB1=wave,
        SPEC_FIB1=np.ones(wave.shape),
        SPEC_ERR_FIB1=np.ones(wave.shape),
        SPEC_DQ_FIB1=dq,
        make_order_vec=lambda: [100],
    )
    # Lines at pixels 38 (too near the edge for 31 + 7.5 km/s), 60 (far enough), 300 and 312 (a pair
    # 12 km/s apart, blended within 5 + 2 * 5 km/s), 600 (isolated) and 900 (20 km/s from the bad pixel).
    pixels = np.array([38, 60, 300, 312, 600, 900])
    line_mask = LineMask(np.exp(pixels * 1.0e3 / C), [0.5, 0.5, 0.5, 0.1, 0.5, 0.5])

    lines_by_order = filter_lines(line_mask, model, 1, [100], vel_half_window=7.5e3, blend_separation=5.0e3, vsini=None)

    np.testing.assert_array_equal(lines_by_order[100].centers, np.exp(np.array([60, 600]) * 1.0e3 / C))


def test_restrict_mask_to_chunk():
    """Only the lines that can shift into the chunk for some velocity of the range are kept."""
    line_mask = LineMask([1.0, 1.5, 1.5001, 2.0], [0.1, 0.2, 0.3, 0.4])

    chunk_lines = restrict_mask_to_chunk(line_mask, 1.499, 1.501, v_min_m_s=-200.0e3, v_max_m_s=200.0e3)

    np.testing.assert_array_equal(chunk_lines.centers, [1.5, 1.5001])
    np.testing.assert_array_equal(chunk_lines.weights, [0.2, 0.3])


def test_plot_line_mask():
    """The template is plotted divided by its continuum, and the lines the CCF filter keeps and rejects are plotted apart."""
    wave = np.exp(np.arange(np.log(1.0), np.log(1.01), 100.0 / C))
    continuum = 1.0 + 0.5 * (wave - 1.0)
    sigma = 1.5e3 / C
    profile = np.ones_like(wave)
    for center, depth in zip([1.002, 1.004, 1.006, 1.006 * (1 + 10.0e3 / C)], [0.5, 0.05, 0.4, 0.3]):
        profile -= depth * np.exp(-0.5 * (np.log(wave / center) / sigma) ** 2)
    flux = continuum * profile
    centers, depths, asymmetry = find_stellar_lines(wave, flux)
    line_mask = LineMask(centers, depths, asymmetry=asymmetry)

    fig = plot_line_mask(line_mask, wave, flux, mask_blend_separation=10.0, mask_max_blend_ratio=0.1, mask_min_depth=0.1, mask_max_asymmetry=0.01)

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
        asymmetry=[0.0, 0.02, 0.5],
    )
    path = tmp_path / "test.mask.fits"
    line_mask.save(path)

    loaded = LineMask.load(path)

    assert loaded.optimized
    assert loaded.metadata == {"min_separation_m_s": 10.0e3}
    np.testing.assert_array_equal(loaded.wave_bias, line_mask.wave_bias)
    assert loaded[1] == {"center": 1.0, "weight": 0.2, "asymmetry": 0.02, "rv_bias": 40.0, "wave_bias": 40.0 / C, "order": 121, "fiber": 1}
    order_lines = loaded.get_order_lines(121, "1")
    assert not order_lines.optimized
    np.testing.assert_array_equal(order_lines.centers, [1.0 + 40.0 / C, 1.1 - 1.1 * 5.0 / C])
    np.testing.assert_array_equal(order_lines.weights, [0.2, 0.3])
    np.testing.assert_array_equal(order_lines.asymmetry, [0.02, 0.5])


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


def test_drop_broad_lines():
    """The line whose CCF is much broader than the others is dropped, and the lines a little narrower or broader than the median are kept."""
    vel = np.arange(-7000.0, 7001.0, 10.0)
    sigmas = [1300.0, 1330.0, 1360.0, 1390.0, 1420.0, 3000.0]
    rvccf = Table({
        "WAVELENGTH": [1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
        "ORDER": [120, 120, 121, 121, 122, 122],
        "RV": np.zeros(6),
        "RV_ERR": np.ones(6),
        "CCF": [-2000.0 + 300.0 * np.exp(-0.5 * (vel / sigma) ** 2) for sigma in sigmas],
        "V_MIN": np.full(6, vel[0]),
        "V_STEP": np.full(6, 10.0),
    })

    kept = _drop_broad_lines(rvccf, max_fwhm=3.0)

    np.testing.assert_array_equal(kept["WAVELENGTH"], [1.0, 1.1, 1.2, 1.3, 1.4])
