"""Tests for ``SpectralExtractionPrimitive``."""

import astropy.units as u
import numpy as np

from hispecdrp import SpectralExtractionPrimitive, datamodels
from hispecdrp.simulations.simulate_rate_map import SimulateRateMap


def test_spectral_extraction_primitive(zemax_cals):
    """Checks that box, optimal and cross-talk extraction of a spectrum with a constant photon flux density,
    rendered without the blaze, give a flat spectrum once divided by each pixel's wavelength width.
    """

    spectrograph = "BSPEC"

    # A constant photon flux density in all three fibers, rendered in every order without the blaze
    wave = np.arange(0.9, 2.5, 2.5e-6) * u.micron
    flux = np.full(wave.size, 1e3) * u.ph / u.s / u.cm**2 / u.micron
    srm = SimulateRateMap(spectrograph)
    srm.set_fiber_spectrum(wave, flux, fiber=1, continuous=True)
    srm.set_fiber_spectrum(wave, flux, fiber=2, continuous=True)
    srm.set_fiber_spectrum(wave, flux, fiber=3, continuous=True)
    rate = srm.create_native_rate_map(apply_blaze=False).astype(np.float32)

    # Noiseless L0
    L0_model = datamodels.L0Model(
        rate=rate,
        meta={"exposure_type": "SPEC", "noiseless": True, "spectrograph": spectrograph},
    )

    # The wavelength of each extracted pixel, in the same order as the extracted spectra
    wavesol = datamodels.open(zemax_cals[spectrograph]["zemax_wavesol"])

    for method in ("box", "optimal", "cross_talk"):
        L1_model = SpectralExtractionPrimitive.call(
            L0_model,
            method=method,
            tracepos=zemax_cals[spectrograph]["tracepos"],
            traceprof=zemax_cals[spectrograph]["traceprof"],
            save_result=False,
        )
        for fiber in (1, 2, 3):
            for i, order in enumerate(L1_model.orders):
                spec = L1_model.spec_uncal[fiber][i] / np.abs(np.gradient(wavesol.wave[fiber][i]))
                assert np.median(spec) > 0, (
                    f"{method} fiber {fiber} order {order}: median(spec) = {np.median(spec):.2e}"
                )
                spec = spec / np.median(spec)
                # The PSF falls off the detector in the first and last ~8 pixels of each order.
                # The 10 px aperture clips part of the PSF, which leaves a drift of up to ~1.4e-3
                # along orders 110-118; dividing by the fiberflat removes it.
                dev = np.max(np.abs(spec[10:-10] - 1))
                assert dev < 2e-3, (
                    f"{method} fiber {fiber} order {order}: max |spec - 1| = {dev:.2e}"
                )
