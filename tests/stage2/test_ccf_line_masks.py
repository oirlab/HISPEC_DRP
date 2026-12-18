"""Tests for the blend, depth and asymmetry cuts of the line-mask CCF (``filter_blended_lines``) on the intrinsic PHOENIX mask."""

import numpy as np
import scipy.constants

from hispecdrp import datamodels
from hispecdrp.primitives.utils.ccf.line_masks import (
    MAX_BERV_M_S,
    ORDER_EDGE_PIXELS,
    drop_lines_off_usable_pixels,
    filter_blended_lines,
    make_line_mask_from_template,
)


# The star of the stellar RV tests and its intrinsic line mask.
TEMPLATE = {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}


def test_filter_blended_lines_defaults(zemax_cals):
    """Checks that the StellarRVCCFPrimitive defaults keep some of the lines, that each kept line
    passes the depth and asymmetry cuts, that every BSPEC order keeps lines that stay inside the
    order at every velocity, and that a bad pixel drops the line on it."""

    # The defaults of StellarRVCCFPrimitive: a blend separation of 10 km/s, a blend ratio of 0.1,
    # a depth of at least 0.02 and an asymmetry of at most 0.075.
    line_mask = make_line_mask_from_template(TEMPLATE)
    lines = filter_blended_lines(
        line_mask,
        min_separation=10.0e3,
        max_blend_ratio=0.1,
        min_depth=0.02,
        max_asymmetry=0.075,
    )

    assert 0 < len(lines) < len(line_mask)
    assert np.all(lines.weights >= 0.02)
    assert np.all(lines.asymmetry <= 0.075)

    # The lines of each BSPEC order of the Zemax wavelengths with every pixel good, for delta lines
    # at every velocity within the largest BERV plus the default 10 km/s half window of 0 km/s.
    wavesol = datamodels.open(zemax_cals["BSPEC"]["zemax_wavesol"])
    vel_min = -MAX_BERV_M_S - 10.0e3
    vel_max = MAX_BERV_M_S + 10.0e3
    for wave in wavesol.wave_fib1:
        good = np.ones(wave.size, dtype=bool)
        order_lines = drop_lines_off_usable_pixels(
            lines,
            wave,
            good,
            vel_min,
            vel_max,
            line_width=0.0,
        )

        # Every order keeps lines, and they stay off the ORDER_EDGE_PIXELS at each end at every velocity.
        assert len(order_lines) > 0
        usable_wave = wave[ORDER_EDGE_PIXELS:-ORDER_EDGE_PIXELS]
        assert np.all(order_lines.centers * (1 + vel_min / scipy.constants.c) >= usable_wave.min())
        assert np.all(order_lines.centers * (1 + vel_max / scipy.constants.c) <= usable_wave.max())

        # A bad pixel at the center of the first kept line drops that line.
        good[np.argmin(np.abs(wave - order_lines.centers[0]))] = False
        order_lines_bad = drop_lines_off_usable_pixels(
            lines,
            wave,
            good,
            vel_min,
            vel_max,
            line_width=0.0,
        )
        assert order_lines.centers[0] not in order_lines_bad.centers


def test_filter_blended_lines_max_asymmetry_zero():
    """Checks that an asymmetry cut of 0 rejects every line, because no line is exactly symmetric."""
    lines = filter_blended_lines(
        make_line_mask_from_template(TEMPLATE),
        min_separation=0.0,
        max_blend_ratio=0.1,
        min_depth=0.0,
        max_asymmetry=0.0,
    )
    assert len(lines) == 0


def test_filter_blended_lines_separation_wider_than_order():
    """Checks that a blend separation of 10,000 km/s, wider than any order, rejects every line,
    because each line then has a more prominent neighbor somewhere in the band."""
    lines = filter_blended_lines(
        make_line_mask_from_template(TEMPLATE),
        min_separation=1.0e7,
        max_blend_ratio=0.1,
        min_depth=0.0,
        max_asymmetry=np.inf,
    )
    assert len(lines) == 0
