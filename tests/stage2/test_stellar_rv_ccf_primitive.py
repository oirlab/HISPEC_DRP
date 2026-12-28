"""Tests for ``StellarRVCCFPrimitive`` with the line-mask CCF on simulated BSPEC L1 spectra of fiber 1."""

import numpy as np
import pytest
import scipy.constants

from hispecdrp import BlazeCorrectionPrimitive, StellarRVCCFPrimitive
from hispecdrp.primitives.utils.ccf.line_masks import make_line_mask_from_template
from hispecdrp.simulations.simulate_level1 import simulate_L1


# The star is a PHOENIX model, and the CCF uses the intrinsic line mask of the same model.
TEMPLATE = {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}

# Ten injected RVs from -25 to +25 km/s, in m/s.
VEL_STAR = np.linspace(-25.0e3, 25.0e3, 10)

# The mean Poisson SNR per pixel over the BSPEC band of the noisy spectra.
MEAN_SNR = 200.0


def simulate_star(zemax_cals, vel_star, max_snr=None, seed=None):
    """Simulates the star in fiber 1 at ``vel_star`` (m/s), without blaze or throughput and in e-/s/µm, and returns the L1 and its fiberflat."""
    model_L1, cals = simulate_L1(
        spectrograph="BSPEC",
        template=TEMPLATE,
        mag_vega=8.0,
        filter_band="J",
        vel_target=vel_star,
        wavesol=zemax_cals["BSPEC"]["zemax_wavesol"],
        lsf=zemax_cals["BSPEC"]["lsf"],
        include_blaze=False,
        include_throughput=False,
        flux_density=True,
        max_snr=max_snr,
        seed=seed,
    )
    return model_L1, cals["fiberflat"]


def measure_rv(model_L1, fiberflat, vel_star, chunk_mode="order", mask_line_width="delta"):
    """Blaze corrects the L1 with its fiberflat, measures its RV with the spline line-mask CCF centered on ``vel_star``, and returns the output L2."""
    model_L2 = BlazeCorrectionPrimitive.call(
        model_L1,
        fiberflat=fiberflat,
        do_fibers=[1],
        show_preview=False,
        save_preview=False,
        save_result=False,
    )
    return StellarRVCCFPrimitive.call(
        model_L2,
        mask=make_line_mask_from_template(TEMPLATE),
        mask_interp="spline",
        mask_line_width=mask_line_width,
        chunk_mode=chunk_mode,
        rvsys=0.0,
        ccf_input_velocity=vel_star,
        vel_half_window=5.0,
        do_fibers=["1"],
        show_preview=False,
        save_preview=False,
        save_result=False,
    )


def get_max_snr(model_L1):
    """Returns the SNR of the brightest pixel that gives a noiseless L1 in e-/s/µm a mean Poisson SNR per pixel of ``MEAN_SNR``."""
    pixel_width = np.abs(np.gradient(model_L1.wave_fib1, axis=1))
    rate = model_L1.spec_uncal_fib1 * pixel_width
    return MEAN_SNR * np.sqrt(np.nanmax(rate)) / np.nanmean(np.sqrt(rate))


def test_stellar_rv_noiseless(zemax_cals):
    """Recovers ten injected RVs from noiseless spectra, in every order, with a BIS that doesn't change with the RV."""
    rv = []
    order_rv = []
    order_bis = []
    for vel_star in VEL_STAR:
        model_L1, fiberflat = simulate_star(zemax_cals, vel_star)
        output = measure_rv(model_L1, fiberflat, vel_star)
        rv.append(output.rvccfavg_fib1["RV"][0] - vel_star)
        order_rv.append(np.asarray(output.rvccf_fib1["RV"]) - vel_star)
        order_bis.append(np.asarray(output.rvccf_fib1["BIS"]))
        # Every BSPEC order gives an RV.
        assert len(output.rvccf_fib1) == 39
    rv = np.array(rv)
    order_rv = np.array(order_rv)
    order_bis = np.array(order_bis)

    # The RV is recovered with the same offset at every injected RV, in the combined RV and in each order.
    assert np.ptp(rv) < 0.05
    assert np.all(np.ptp(order_rv, axis=0) < 0.5)
    assert np.all(np.abs(rv) < 15.0)
    assert np.all(np.abs(order_rv) < 150.0)

    # The BIS of each order doesn't change with the RV, and is small in the median over orders.
    assert np.all(np.ptp(order_bis, axis=0) < 1.0)
    assert np.all(np.abs(np.median(order_bis, axis=1)) < 20.0)
    assert np.all(np.abs(order_bis) < 200.0)


@pytest.mark.slow
def test_stellar_rv_snr200(zemax_cals):
    """Recovers ten injected RVs from spectra with a mean SNR of 200 per pixel, in every order, with RVs and BIS that match the noiseless ones within their errors."""
    for i, vel_star in enumerate(VEL_STAR):
        model_noiseless, fiberflat = simulate_star(zemax_cals, vel_star)
        model_noisy, _ = simulate_star(
            zemax_cals,
            vel_star,
            max_snr=get_max_snr(model_noiseless),
            seed=i,
        )
        noiseless = measure_rv(model_noiseless, fiberflat, vel_star)
        noisy = measure_rv(model_noisy, fiberflat, vel_star)
        np.testing.assert_array_equal(noisy.rvccf_fib1["ORDER"], noiseless.rvccf_fib1["ORDER"])

        # The combined RV matches the noiseless one within its error.
        rv_noisy = noisy.rvccfavg_fib1["RV"][0]
        rv_noiseless = noiseless.rvccfavg_fib1["RV"][0]
        assert abs(rv_noisy - rv_noiseless) < 3 * noisy.rvccfavg_fib1["RV_ERR"][0]

        # The RV and BIS of each order match the noiseless ones within their errors.
        rv_pull = (noisy.rvccf_fib1["RV"] - noiseless.rvccf_fib1["RV"]) / noisy.rvccf_fib1["RV_ERR"]
        bis_pull = (noisy.rvccf_fib1["BIS"] - noiseless.rvccf_fib1["BIS"]) / noisy.rvccf_fib1[
            "BIS_ERR"
        ]
        assert np.all(np.abs(rv_pull) < 5.0)
        assert np.all(np.abs(bis_pull) < 5.0)


def test_stellar_rv_chunk_modes_and_line_widths(zemax_cals):
    """Recovers an injected RV of 10 km/s from a noiseless spectrum with delta and one-pixel tophat lines, chunked by order and line by line."""
    vel_star = 10.0e3
    model_L1, fiberflat = simulate_star(zemax_cals, vel_star)

    # The median width of a pixel in km/s.
    wave = model_L1.wave_fib1
    pixel_width_vel = (
        scipy.constants.c * np.nanmedian(np.abs(np.gradient(wave, axis=1)) / wave) / 1000.0
    )

    order_delta = measure_rv(
        model_L1,
        fiberflat,
        vel_star,
        chunk_mode="order",
        mask_line_width="delta",
    )
    order_tophat = measure_rv(
        model_L1,
        fiberflat,
        vel_star,
        chunk_mode="order",
        mask_line_width=pixel_width_vel,
    )
    lbl_delta = measure_rv(model_L1, fiberflat, vel_star, chunk_mode="lbl", mask_line_width="delta")
    lbl_tophat = measure_rv(
        model_L1,
        fiberflat,
        vel_star,
        chunk_mode="lbl",
        mask_line_width=pixel_width_vel,
    )

    assert abs(order_delta.rvccfavg_fib1["RV"][0] - vel_star) < 15.0
    assert abs(order_tophat.rvccfavg_fib1["RV"][0] - vel_star) < 15.0
    assert abs(lbl_delta.rvccfavg_fib1["RV"][0] - vel_star) < 15.0
    assert abs(lbl_tophat.rvccfavg_fib1["RV"][0] - vel_star) < 15.0
