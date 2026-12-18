"""Tests for the 2MASS magnitude helpers and the 2MASS filter curves in ``hispecdrp.utils.photometry``."""

import numpy as np
import pytest

from hispecdrp.utils.photometry import (
    fetch_svo_2mass_filter,
    resolve_twomass_mag_ab,
    twomass_ab_to_vega,
    twomass_vega_to_ab,
)


def test_twomass_vega_ab():
    """Checks that the Vega to AB conversion adds each band's offset and that the AB to Vega conversion undoes it."""
    assert twomass_vega_to_ab(5.0, "J") == pytest.approx(5.910)
    assert twomass_vega_to_ab(5.0, "H") == pytest.approx(6.390)
    assert twomass_vega_to_ab(5.0, "K") == pytest.approx(6.850)
    assert twomass_ab_to_vega(5.910, "J") == pytest.approx(5.0)
    assert twomass_ab_to_vega(6.390, "H") == pytest.approx(5.0)
    assert twomass_ab_to_vega(6.850, "K") == pytest.approx(5.0)


def test_resolve_twomass_mag_ab():
    """Checks that an AB magnitude is kept as it is and that a Vega magnitude is converted to AB and takes precedence."""
    assert resolve_twomass_mag_ab(mag_ab=3.05, filter_band="J") == (3.05, "J")
    mag_ab, band = resolve_twomass_mag_ab(mag_ab=3.05, mag_vega=2.14, filter_band="J")
    assert band == "J"
    assert mag_ab == pytest.approx(2.14 + 0.910)


def test_fetch_svo_2mass_filter():
    """Checks that the 2MASS J filter curve from the SVO service spans the J band (this needs the network)."""
    try:
        wl_um, trans = fetch_svo_2mass_filter("J")
    except OSError:
        pytest.skip("SVO filter service unreachable (network or server)")
    assert len(wl_um) == len(trans)
    assert np.all(np.isfinite(wl_um))
    assert np.all(np.isfinite(trans))
    # The 2MASS J curve spans 1.062 to 1.45 microns
    assert wl_um.min() > 1.0 and wl_um.max() < 1.5
