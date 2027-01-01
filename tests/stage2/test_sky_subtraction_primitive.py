"""Tests for ``SkySubtractionPrimitive``."""

import astropy.units as u
import numpy as np

from hispecdrp import SkySubtractionPrimitive
from hispecdrp.datamodels.dqflags import DQ_FLAGS
from hispecdrp.simulations.simulate_level1 import simulate_L1


def test_sky_subtraction_primitive(zemax_cals):
    """Subtracting the sky of fiber 2 from fiber 1 of a simulated L1 leaves the flat spectrum alone."""

    # The same noiseless flat spectrum without and with the sky, in every BSPEC order, with no blaze
    # and in e-/s/µm. simulate_L1 adds the sky to fiber 1 and puts it alone in fiber 2, labeled SKY.
    wave = np.linspace(0.8, 3.0, 1000) * u.micron
    flux = np.ones(wave.size) * u.erg / u.s / u.cm**2 / u.AA
    model_flat, _ = simulate_L1(
        spectrograph="BSPEC",
        template=(wave, flux),
        mag_vega=8.0,
        filter_band="J",
        wavesol=zemax_cals["BSPEC"]["zemax_wavesol"],
        lsf=zemax_cals["BSPEC"]["lsf"],
        include_blaze=False,
        flux_density=True,
    )
    model_sky, cals = simulate_L1(
        spectrograph="BSPEC",
        template=(wave, flux),
        mag_vega=8.0,
        filter_band="J",
        wavesol=zemax_cals["BSPEC"]["zemax_wavesol"],
        lsf=zemax_cals["BSPEC"]["lsf"],
        include_blaze=False,
        flux_density=True,
        fibers={1: "science", 2: "sky"},
        include_sky=True,
    )

    sky_subtracted = SkySubtractionPrimitive.call(
        model_sky,
        fiberflat=cals["fiberflat"],
        show_preview=False,
        save_preview=False,
        save_result=False,
    )

    # The pixels of fiber 1 outside the wavelengths of fiber 2 are flagged DO_NOT_USE.
    wave1 = model_sky.wave_fib1
    wave2 = model_sky.wave_fib2
    outside = (wave1 < wave2.min(axis=1, keepdims=True)) | (
        wave1 > wave2.max(axis=1, keepdims=True)
    )
    flagged = (sky_subtracted.spec_dq_fib1 & DQ_FLAGS["DO_NOT_USE"]).astype(bool)
    np.testing.assert_array_equal(flagged, outside)

    # Everywhere else the sky-subtracted fiber 1 is the flat spectrum alone, to within 1% of the
    # brightest sky pixel.
    sky_max = np.nanmax(model_sky.spec_uncal_fib2)
    spec = sky_subtracted.spec_fib1[~outside].astype(np.float64)
    flat = model_flat.spec_uncal_fib1[~outside].astype(np.float64)
    np.testing.assert_allclose(spec, flat, rtol=0, atol=0.01 * sky_max)
