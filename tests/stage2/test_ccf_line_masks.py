"""Tests for the PHOENIX line masks after the default line cuts of ``StellarRVCCFPrimitive``."""

import numpy as np
import scipy.constants

from hispecdrp.primitives.stellar_rv.stellar_rv_primitive import StellarRVCCFPrimitive
from hispecdrp.primitives.utils.ccf.line_masks import (
    filter_blended_lines,
    make_line_mask_from_template,
)


def test_filtered_line_mask():
    """Checks that the 3000 K and 4000 K PHOENIX masks of a star with no rotation keep a reasonable number of lines after the primitive's default prominence, separation, blend, depth, asymmetry, width and tilt cuts, and that no two kept lines are closer than 4 km/s."""
    params = StellarRVCCFPrimitive.PARAMETERS
    for teff, min_lines, max_lines in [(3000, 5000, 5500), (4000, 4500, 5000)]:
        line_mask = make_line_mask_from_template(
            {"teff": teff, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0},
        )
        lines = filter_blended_lines(
            line_mask,
            0.0,
            params["mask_max_blend_ratio"],
            params["mask_min_depth"],
            params["mask_max_asymmetry"],
            params["mask_max_line_width"],
            params["mask_min_prominence"],
            1.0e3 * params["mask_min_line_sep"],
        )
        lines = lines[lines["TILT"] <= params["mask_max_tilt"]]

        assert min_lines <= len(lines) <= max_lines
        centers = lines["CENTER"].data
        separation = np.diff(centers) / centers[:-1] * scipy.constants.c
        assert np.all(separation >= 4.0e3)
