"""Tests for ``simulate_L1``."""

import astropy.units as u
import numpy as np
import pytest
import scipy.constants
from scipy.signal import find_peaks

from hispecdrp.datamodels.dqflags import DQ_FLAGS
from hispecdrp.datamodels.hispec_config import HISPECConfig
from hispecdrp.simulations.simulate_level1 import simulate_L1
from hispecdrp.utils.photometry import scale_to_2mass_mag
from hispecdrp.utils.spectral_template_utils import get_spectral_template_path, load_btsettl_spectrum

TEMPLATE = "lte040.0-4.5-0.0a+0.0.BT-Settl.spec.7.h5"

# Five BSPEC orders spread across the band, to keep the simulations fast.
ORDERS = [114, 122, 130, 138, 146]
ROWS = [HISPECConfig.get_order_list("BSPEC").index(order) for order in ORDERS]


@pytest.mark.cal_db
def test_simulate_L1_star():
    """The star's photons per pixel, the LSF's flux conservation, and max_snr."""
    model_L1, cals = simulate_L1(
        spectrograph='BSPEC',
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band='J',
        orders=ORDERS,
        wavesol='zemax',
        lsf=False,
    )
    assert cals['wavesol'].meta.cal_type == 'zemax_wavesol'
    spec = model_L1.spec_uncal_fib1.astype(np.float64)

    # Without an LSF, each pixel is the scaled template's photons per pixel times the blaze and throughput.
    wave = model_L1.wave_fib1[ROWS]
    template_wave, template_flux = load_btsettl_spectrum(get_spectral_template_path(TEMPLATE))
    srt = np.argsort(template_wave)
    template_wave, template_flux = template_wave[srt], template_flux[srt]
    template_flux = scale_to_2mass_mag(template_wave, template_flux, mag_ab=8.0 + 0.910, filter_band='J')
    flux = np.interp(wave, template_wave.to_value(u.micron), template_flux.to_value(u.erg / u.s / u.cm**2 / u.AA))
    area_cm2 = (np.pi * (HISPECConfig.telescope_primary_diameter / 2) ** 2).to_value(u.cm**2)
    photon_energy = scipy.constants.h * 1.0e7 * scipy.constants.c * 1.0e2 / (wave * 1.0e-4)  # erg
    expected = flux * area_cm2 * 1.0e4 / photon_energy * np.abs(np.gradient(wave, axis=1)) * cals['fiberflat'].spec_fib1[ROWS]
    np.testing.assert_allclose(spec[ROWS], expected, rtol=2.0e-3)

    # The other orders are NaN and flagged DO_NOT_USE.
    other_rows = np.setdiff1d(np.arange(spec.shape[0]), ROWS)
    assert np.all(np.isnan(spec[other_rows]))
    assert np.all(model_L1.spec_uncal_dq_fib1[other_rows] & DQ_FLAGS['DO_NOT_USE'])

    # The throughput (on by default above) passes only a few percent of the flux. The BSPEC
    # throughput curve runs from 3.4% to 7.6% over the band, so the passed fraction lies inside it.
    model_no_throughput, _ = simulate_L1(
        spectrograph='BSPEC',
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band='J',
        orders=ORDERS,
        wavesol='zemax',
        lsf=False,
        throughput=False,
    )
    throughput_fraction = np.nansum(spec) / np.nansum(model_no_throughput.spec_uncal_fib1.astype(np.float64))
    assert 0.03 < throughput_fraction < 0.08

    # The LSF from the cal DB conserves each order's flux.
    model_lsf, cals_lsf = simulate_L1(
        spectrograph='BSPEC',
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band='J',
        orders=ORDERS,
        wavesol='zemax',
    )
    assert cals_lsf['lsf'].meta.cal_type == 'lsf'
    np.testing.assert_allclose(
        model_lsf.spec_uncal_fib1[ROWS].astype(np.float64).sum(axis=1),
        spec[ROWS].sum(axis=1),
        rtol=5e-5,
    )

    # The Zemax effective LSF also conserves each order's flux.
    model_epsf, _ = simulate_L1(
        spectrograph='BSPEC',
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band='J',
        orders=ORDERS,
        wavesol='zemax',
        lsf='zemax_epsf',
    )
    np.testing.assert_allclose(
        model_epsf.spec_uncal_fib1[ROWS].astype(np.float64).sum(axis=1),
        spec[ROWS].sum(axis=1),
        rtol=5e-5,
    )

    # With max_snr, the brightest pixel has SNR max_snr, and the noisy total flux matches the
    # noiseless one to ~7 sigma of its Poisson noise (1 sigma ~ 3.3e-5).
    max_snr = 300
    model_snr, _ = simulate_L1(
        spectrograph='BSPEC',
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band='J',
        orders=ORDERS,
        wavesol='zemax',
        lsf=False,
        max_snr=max_snr,
        seed=0,
    )
    np.testing.assert_allclose(model_snr.meta.exposure_time, max_snr**2 / np.nanmax(spec), rtol=1e-4)
    np.testing.assert_allclose(np.nansum(model_snr.spec_uncal_fib1.astype(np.float64)), np.nansum(spec), rtol=2.3e-4)


@pytest.mark.cal_db
def test_simulate_L1_star_sky_etalon():
    """The sky goes in fibers 1 and 2 and the etalon lines in fiber 3, as bright as the star's brightest pixel."""
    model_star, _ = simulate_L1(
        spectrograph='BSPEC',
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band='J',
        orders=ORDERS,
    )
    model_sky, _ = simulate_L1(
        spectrograph='BSPEC',
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band='J',
        orders=ORDERS,
        sky_fiber=True,
    )
    model_all, _ = simulate_L1(
        spectrograph='BSPEC',
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band='J',
        orders=ORDERS,
        sky_fiber=True,
        etalon_fiber=True,
    )
    assert model_all.meta.object_fiber1 == "SCIENCE"
    assert model_all.meta.object_fiber2 == "SKY"
    assert model_all.meta.object_fiber3 == "ETALON-B"

    # The same sky is added to fiber 1 and put in fiber 2.
    sky_fib1 = model_sky.spec_uncal_fib1[ROWS].astype(np.float64) - model_star.spec_uncal_fib1[ROWS].astype(np.float64)
    sky_fib2 = model_sky.spec_uncal_fib2[ROWS].astype(np.float64)
    assert sky_fib2.sum() > 0
    np.testing.assert_allclose(sky_fib1.sum(), sky_fib2.sum(), rtol=0.005)

    # The etalon's brightest pixel equals the brightest pixel of fiber 1.
    etalon = model_all.spec_uncal_fib3.astype(np.float64)
    np.testing.assert_allclose(np.nanmax(etalon), np.nanmax(model_all.spec_uncal_fib1), rtol=1e-4)

    # Each order has the expected number of etalon lines, at integer multiples of the FSR (30 GHz).
    fsr = 30e9
    for row in ROWS:
        wave_m = model_all.wave_fib3[row] * 1e-6
        peaks, _ = find_peaks(etalon[row], height=0.05 * np.nanmax(etalon[row]), distance=10)
        expected_count = (scipy.constants.c / wave_m.min() - scipy.constants.c / wave_m.max()) / fsr
        assert abs(peaks.size - expected_count) <= 2
        nu_over_fsr = scipy.constants.c / wave_m[peaks] / fsr
        assert np.max(np.abs(nu_over_fsr - np.round(nu_over_fsr))) < 0.03
