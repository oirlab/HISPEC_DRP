"""Tests for ``simulate_L0``."""

from astropy import units as u
import numpy as np

from hispecdrp import datamodels
from hispecdrp.datamodels.hispec_config import HISPECConfig
from hispecdrp.primitives.spectral_extraction.extract_box import extract_spectrum_box
from hispecdrp.simulations.simulate_level0 import make_rate_map, simulate_L0


# Five BSPEC orders spread across the band (1.00 to 1.29 microns), to keep the simulations fast.
ORDERS = [114, 122, 130, 138, 146]


def get_box_flux(rate: np.ndarray, trace_positions: np.ndarray) -> float:
    """Box-extracts every order of one fiber with a 10 px aperture and returns the summed flux."""
    total = 0.0
    for tp in trace_positions:
        result = extract_spectrum_box(
            input_data=rate,
            input_err=None,
            input_dq=None,
            input_var_rnoise=None,
            input_var_poisson=None,
            input_mid_time=None,
            trace_positions=tp,
            extraction_aperture=10,
        )
        total += result["spec"].sum()
    return total


def test_simulate_L0_flatspec(zemax_cals):
    """Checks that a flat spectrum lands on the fiber 1 traces, that the throughput passes a few percent of it, and that max_snr sets the exposure time."""
    template_wave = np.linspace(0.8, 1.3, 10_000) * u.micron
    template = np.ones_like(template_wave) * u.erg / u.s / u.cm**2 / u.AA

    # The light is placed with the Zemax model's own wavelengths, as in the Zemax cals.
    model_L0 = simulate_L0(
        spectrograph="BSPEC",
        template=(template_wave, template),
        mag_vega=4.0,
        filter_band="J",
        orders=ORDERS,
        wavesol=None,
        fibers={1: "science"},
    )
    tracepos = datamodels.open(zemax_cals["BSPEC"]["tracepos"])

    # A noiseless rate map of the full detector with the star in fiber 1 only.
    assert isinstance(model_L0, datamodels.L0Model)
    assert model_L0.rate.shape == HISPECConfig.DETECTOR_SIZE
    assert (
        model_L0.meta.object_fiber1,
        model_L0.meta.object_fiber2,
        model_L0.meta.object_fiber3,
    ) == ("SCIENCE", "BLOCKED", "BLOCKED")
    assert np.all(model_L0.rate_err == 0)

    # Nearly all of the flux is box-extracted along the fiber 1 traces (the cal has all orders;
    # the unsimulated ones are dark).
    rate = model_L0.rate.astype(np.float64)
    assert get_box_flux(rate, tracepos.pos_fib1) / rate.sum() > 0.99

    # The throughput (on by default above) passes only a few percent of the flux. The BSPEC
    # throughput curve runs from 3.4% to 7.6% over the band, so the passed fraction lies inside it.
    model_no_throughput = simulate_L0(
        spectrograph="BSPEC",
        template=(template_wave, template),
        mag_vega=4.0,
        filter_band="J",
        orders=ORDERS,
        wavesol=None,
        include_throughput=False,
    )
    throughput_fraction = rate.sum() / model_no_throughput.rate.astype(np.float64).sum()
    assert 0.03 < throughput_fraction < 0.08

    # One magnitude fainter with max_snr: the exposure time gives an SNR of max_snr in the brightest
    # pixel of the 1D spectrum, the rate map summed over the 10-pixel box on each trace.
    _, _, _, spectrum_rate = make_rate_map(
        spectrograph="BSPEC",
        template=(template_wave, template),
        mag_vega=4.0,
        filter_band="J",
        orders=ORDERS,
        wavesol=None,
        fibers={1: "science"},
        return_spectrum_rate=True,
    )
    max_snr = 300
    model_snr = simulate_L0(
        spectrograph="BSPEC",
        template=(template_wave, template),
        mag_vega=5.0,
        filter_band="J",
        orders=ORDERS,
        wavesol=None,
        max_snr=max_snr,
        seed=0,
    )
    peak_rate = spectrum_rate.max() * 10**-0.4
    np.testing.assert_allclose(model_snr.meta.exposure_time, max_snr**2 / peak_rate, rtol=1e-4)
    # The noisy total flux matches the noiseless one to ~4 sigma of its Poisson noise (1 sigma ~ 3.3e-5).
    np.testing.assert_allclose(model_snr.rate.sum(), rate.sum() * 10**-0.4, rtol=1.3e-4)


def test_simulate_L0_star_sky_etalon(zemax_cals):
    """Checks that the sky goes in fibers 1 and 2 and the etalon in fiber 3, as bright as the star's brightest pixel."""
    # Each source is rendered on its own, so subtracting the star-only run leaves just the sky.
    template_wave = np.linspace(0.8, 1.5, 10_000) * u.micron
    template = np.ones_like(template_wave.value) * u.erg / u.s / u.cm**2 / u.AA

    model_star = simulate_L0(
        spectrograph="BSPEC",
        template=(template_wave, template),
        mag_vega=4.0,
        filter_band="J",
        orders=ORDERS,
        wavesol=None,
        include_throughput=False,
    )
    model_sky = simulate_L0(
        spectrograph="BSPEC",
        template=(template_wave, template),
        mag_vega=4.0,
        filter_band="J",
        orders=ORDERS,
        wavesol=None,
        include_throughput=False,
        fibers={1: "science", 2: "sky"},
        include_sky=True,
    )
    model_all = simulate_L0(
        spectrograph="BSPEC",
        template=(template_wave, template),
        mag_vega=4.0,
        filter_band="J",
        orders=ORDERS,
        wavesol=None,
        include_throughput=False,
        fibers={1: "science", 2: "sky", 3: "etalon"},
        include_sky=True,
    )
    assert model_all.meta.object_fiber1 == "SCIENCE"
    assert model_all.meta.object_fiber2 == "SKY"
    assert model_all.meta.object_fiber3 == "ETALON-B"

    star = model_star.rate.astype(np.float64)
    sky = model_sky.rate.astype(np.float64) - star
    etalon = model_all.rate.astype(np.float64) - model_sky.rate.astype(np.float64)
    tracepos = datamodels.open(zemax_cals["BSPEC"]["tracepos"])

    # The etalon lies on fiber 3, and its brightest pixel equals the star's brightest pixel.
    assert get_box_flux(etalon, tracepos.pos_fib3) / etalon.sum() > 0.99
    np.testing.assert_allclose(etalon.max(), star.max(), rtol=1e-4)

    # The same sky is added to fiber 1 and rendered in fiber 2.
    sky_fib1 = get_box_flux(sky, tracepos.pos_fib1)
    sky_fib2 = get_box_flux(sky, tracepos.pos_fib2)
    assert sky_fib2 > 0
    np.testing.assert_allclose(sky_fib1, sky_fib2, rtol=0.05)
