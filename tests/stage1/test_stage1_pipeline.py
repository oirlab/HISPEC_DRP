"""Tests for ``Stage1Pipeline``.
"""
import astropy.units as u
import numpy as np

from hispecdrp import Stage1Pipeline, datamodels
from hispecdrp.simulations.simulate_rate_map import SimulateRateMap


def test_stage1_pipeline(zemax_cals):
    """Checks that Stage1Pipeline extracts a simulated L0 and gives every fiber and order the
    wavelengths of the wavelength solution it is given.
    """

    spectrograph = 'BSPEC'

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
        meta={'exposure_type': 'SPEC', 'noiseless' : True, 'spectrograph': spectrograph},
    )

    L1_model = Stage1Pipeline.call(
        L0_model,
        primitives={
            'spec_extract': {
                'tracepos': zemax_cals[spectrograph]['tracepos'],
                'traceprof': zemax_cals[spectrograph]['traceprof'],
            },
            'set_wavesol': {
                'wavesol': zemax_cals[spectrograph]['zemax_wavesol'],
            },
        },
        save_result=False,
    )

    # The wavelengths of every fiber and order are those of the wavelength solution
    wavesol = datamodels.open(zemax_cals[spectrograph]['zemax_wavesol'])
    for fiber in (1, 2, 3):
        assert np.all(np.isfinite(L1_model.wave[fiber]))
        np.testing.assert_array_equal(L1_model.wave[fiber], wavesol.wave[fiber])
