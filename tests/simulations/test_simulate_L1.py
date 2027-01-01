"""Tests for ``simulate_L1``."""

import astropy.units as u
import numpy as np
import pytest
import scipy.constants
from scipy.signal import find_peaks

from hispecdrp.datamodels.hispec_config import HISPECConfig
from hispecdrp.primitives.utils.phoenix import get_phoenix_template
from hispecdrp.simulations.simulate_level1 import simulate_L1
from hispecdrp.utils.photometry import scale_to_2mass_mag


def test_simulate_L1_star(zemax_cals):
    """Checks the star's photons per pixel, the flux conservation of the LSF, and that max_snr sets the exposure time."""
    model_L1, cals = simulate_L1(
        spectrograph="BSPEC",
        template={"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0},
        mag_vega=8.0,
        filter_band="J",
        wavesol=zemax_cals["BSPEC"]["zemax_wavesol"],
        lsf=False,
    )
    assert cals["wavesol"].meta.cal_type == "zemax_wavesol"
    spec = model_L1.spec_uncal_fib1.astype(np.float64)

    # Without an LSF, each order's photons, divided by the blaze and throughput, are the scaled
    # template's photons integrated over the order's pixels, on the template's own samples.
    wave = model_L1.wave_fib1
    template_wave, template_flux = get_phoenix_template(
        {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0},
    )
    template_flux = template_flux.to(u.erg / u.s / u.cm**2 / u.AA)
    template_flux = scale_to_2mass_mag(
        template_wave,
        template_flux,
        mag_ab=8.0 + 0.910,
        filter_band="J",
    )
    template_wave = template_wave.to_value(u.micron)
    template_flux = template_flux.to_value(u.erg / u.s / u.cm**2 / u.AA)
    area_cm2 = HISPECConfig.telescope_primary_area.to_value(u.cm**2)
    photon_energy = (
        scipy.constants.h * 1.0e7 * scipy.constants.c * 1.0e2 / (template_wave * 1.0e-4)
    )  # erg
    # Photons per second per micron (the flux is per Angstrom)
    photon_density = template_flux * area_cm2 * 1.0e4 / photon_energy
    Norders = wave.shape[0]
    measured = np.zeros(Norders)
    expected = np.zeros(Norders)
    for row in range(Norders):
        measured[row] = np.sum(spec[row] / cals["fiberflat"].spec_fib1[row])
        # The order's pixels reach half a pixel past its first and last pixel centers
        order_wave = np.sort(wave[row])
        lo = order_wave[0] - 0.5 * (order_wave[1] - order_wave[0])
        hi = order_wave[-1] + 0.5 * (order_wave[-1] - order_wave[-2])
        in_order = (template_wave >= lo) & (template_wave <= hi)
        expected[row] = np.trapezoid(photon_density[in_order], template_wave[in_order])
    np.testing.assert_allclose(measured, expected, rtol=1.0e-3)

    # The throughput (on by default above) passes only a few percent of the flux. The BSPEC
    # throughput curve runs from 3.4% to 7.6% over the band, so the passed fraction lies inside it.
    model_no_throughput, _ = simulate_L1(
        spectrograph="BSPEC",
        template={"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0},
        mag_vega=8.0,
        filter_band="J",
        wavesol=zemax_cals["BSPEC"]["zemax_wavesol"],
        lsf=False,
        include_throughput=False,
    )
    throughput_fraction = np.nansum(spec) / np.nansum(
        model_no_throughput.spec_uncal_fib1.astype(np.float64),
    )
    assert 0.03 < throughput_fraction < 0.08

    # The LSF cal conserves each order's flux.
    model_lsf, cals_lsf = simulate_L1(
        spectrograph="BSPEC",
        template={"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0},
        mag_vega=8.0,
        filter_band="J",
        wavesol=zemax_cals["BSPEC"]["zemax_wavesol"],
        lsf=zemax_cals["BSPEC"]["lsf"],
    )
    assert cals_lsf["lsf"].meta.cal_type == "lsf"
    np.testing.assert_allclose(
        model_lsf.spec_uncal_fib1.astype(np.float64).sum(axis=1),
        spec.sum(axis=1),
        rtol=5e-5,
    )

    # The Zemax effective LSF also conserves each order's flux.
    model_epsf, _ = simulate_L1(
        spectrograph="BSPEC",
        template={"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0},
        mag_vega=8.0,
        filter_band="J",
        wavesol=zemax_cals["BSPEC"]["zemax_wavesol"],
        lsf="zemax",
    )
    np.testing.assert_allclose(
        model_epsf.spec_uncal_fib1.astype(np.float64).sum(axis=1),
        spec.sum(axis=1),
        rtol=5e-5,
    )

    # With max_snr, the brightest pixel has SNR max_snr, and the noisy total flux matches the
    # noiseless one to ~7 sigma of its Poisson noise (1 sigma ~ 3.3e-5).
    max_snr = 300
    model_snr, _ = simulate_L1(
        spectrograph="BSPEC",
        template={"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0},
        mag_vega=8.0,
        filter_band="J",
        wavesol=zemax_cals["BSPEC"]["zemax_wavesol"],
        lsf=False,
        max_snr=max_snr,
        seed=0,
    )
    np.testing.assert_allclose(
        model_snr.meta.exposure_time,
        max_snr**2 / np.nanmax(spec),
        rtol=1e-4,
    )
    np.testing.assert_allclose(
        np.nansum(model_snr.spec_uncal_fib1.astype(np.float64)),
        np.nansum(spec),
        rtol=2.3e-4,
    )


@pytest.mark.slow
def test_simulate_L1_star_sky_etalon(zemax_cals):
    """Checks that the sky goes in fibers 1 and 2 and the etalon lines in fiber 3, as bright as the star's brightest pixel."""
    model_star, _ = simulate_L1(
        spectrograph="BSPEC",
        template={"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0},
        mag_vega=8.0,
        filter_band="J",
        wavesol=zemax_cals["BSPEC"]["zemax_wavesol"],
        lsf=zemax_cals["BSPEC"]["lsf"],
    )
    model_sky, _ = simulate_L1(
        spectrograph="BSPEC",
        template={"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0},
        mag_vega=8.0,
        filter_band="J",
        wavesol=zemax_cals["BSPEC"]["zemax_wavesol"],
        lsf=zemax_cals["BSPEC"]["lsf"],
        fibers={1: "science", 2: "sky"},
        include_sky=True,
    )
    model_all, cals_all = simulate_L1(
        spectrograph="BSPEC",
        template={"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0},
        mag_vega=8.0,
        filter_band="J",
        wavesol=zemax_cals["BSPEC"]["zemax_wavesol"],
        lsf=zemax_cals["BSPEC"]["lsf"],
        fibers={1: "science", 2: "sky", 3: "etalon"},
        include_sky=True,
    )
    assert model_all.meta.object_fiber1 == "SCIENCE"
    assert model_all.meta.object_fiber2 == "SKY"
    assert model_all.meta.object_fiber3 == "ETALON-B"

    # The same sky is added to fiber 1 and put in fiber 2. The fibers' orders are shifted by about
    # 100 pixels from each other, so the sky is summed over the wavelengths both fibers cover.
    sky_fib1 = model_sky.spec_uncal_fib1.astype(np.float64) - model_star.spec_uncal_fib1.astype(
        np.float64,
    )
    sky_fib2 = model_sky.spec_uncal_fib2.astype(np.float64)
    wave_fib1 = model_sky.wave_fib1
    wave_fib2 = model_sky.wave_fib2
    wave_lo = np.maximum(wave_fib1.min(axis=1), wave_fib2.min(axis=1))[:, None]
    wave_hi = np.minimum(wave_fib1.max(axis=1), wave_fib2.max(axis=1))[:, None]
    in_fib1 = (wave_fib1 >= wave_lo) & (wave_fib1 <= wave_hi)
    in_fib2 = (wave_fib2 >= wave_lo) & (wave_fib2 <= wave_hi)
    assert np.nansum(sky_fib2) > 0
    np.testing.assert_allclose(
        np.nansum(sky_fib1[in_fib1]),
        np.nansum(sky_fib2[in_fib2]),
        rtol=0.005,
    )

    # The etalon's brightest pixel equals the brightest pixel of fiber 1.
    etalon = model_all.spec_uncal_fib3.astype(np.float64)
    np.testing.assert_allclose(np.nanmax(etalon), np.nanmax(model_all.spec_uncal_fib1), rtol=1e-4)

    # Each order has the expected number of etalon lines, at integer multiples of the FSR (30 GHz).
    # The etalon is divided by the fiberflat, so the lines where the blaze is faint are as high as the others.
    etalon_flat = etalon / cals_all["fiberflat"].spec_fib3
    fsr = 30e9
    for row in range(etalon.shape[0]):
        wave_m = model_all.wave_fib3[row] * 1e-6
        peaks, _ = find_peaks(
            etalon_flat[row],
            height=0.05 * np.nanmax(etalon_flat[row]),
            distance=10,
        )
        expected_count = (scipy.constants.c / wave_m.min() - scipy.constants.c / wave_m.max()) / fsr
        assert abs(peaks.size - expected_count) <= 2
        nu_over_fsr = scipy.constants.c / wave_m[peaks] / fsr
        assert np.max(np.abs(nu_over_fsr - np.round(nu_over_fsr))) < 0.03
