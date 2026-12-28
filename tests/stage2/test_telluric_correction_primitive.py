"""Tests for ``TelluricCorrectionPrimitive``."""

import astropy.units as u
import numpy as np

from hispecdrp import TelluricCorrectionPrimitive
from hispecdrp.datamodels.dqflags import DQ_FLAGS
from hispecdrp.simulations.simulate_level1 import simulate_L1


def test_telluric_correction_primitive(zemax_cals):
    """Dividing a simulated L1 of a flat spectrum with tellurics by the telluric model gives the
    flat spectrum alone."""

    # The same noiseless flat spectrum without and with the tellurics, in every BSPEC order, with
    # no blaze or throughput and in e-/s/µm, rendered with the LFC wavesol and LSF of the Zemax cals.
    cals = zemax_cals["BSPEC"]
    wave = np.linspace(0.8, 3.0, 1000) * u.micron
    flux = np.ones(wave.size) * u.ph / u.s / u.cm**2 / u.micron
    meta = {"airmass_start": 1.2, "airmass_end": 1.2}
    model_flat, _ = simulate_L1(
        spectrograph="BSPEC",
        template=(wave, flux),
        mag_vega=8.0,
        filter_band="J",
        meta=meta,
        wavesol=cals["lfc_wavesol_L0"],
        lsf=cals["lsf"],
        include_blaze=False,
        flux_density=True,
        include_throughput=False,
    )
    model_tell, _ = simulate_L1(
        spectrograph="BSPEC",
        template=(wave, flux),
        mag_vega=8.0,
        filter_band="J",
        meta=meta,
        wavesol=cals["lfc_wavesol_L0"],
        lsf=cals["lsf"],
        include_blaze=False,
        flux_density=True,
        include_tellurics=True,
        include_throughput=False,
    )

    corrected = TelluricCorrectionPrimitive.call(
        model_tell,
        lsf=cals["lsf"],
        show_preview=False,
        save_preview=False,
        save_result=False,
    )

    # The pixels where the telluric model is below 0.5 are flagged TELLURIC.
    tel = corrected.tel_fib1
    flagged = (corrected.spec_dq_fib1 & DQ_FLAGS["TELLURIC"]).astype(bool)
    np.testing.assert_array_equal(flagged, tel < 0.5)

    # Everywhere else the corrected fiber 1 is the flat spectrum alone. The tellurics remove up
    # to 50% of the flux of these pixels, and the largest relative difference left was 1.02e-6
    # on 2026-12-15.
    spec = corrected.spec_fib1[~flagged].astype(np.float64)
    flat = model_flat.spec_uncal_fib1[~flagged].astype(np.float64)
    np.testing.assert_allclose(spec, flat, rtol=1.3e-6)
