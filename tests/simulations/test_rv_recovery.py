"""Tests the recovery of injected RVs from simulated noiseless BSPEC L0 rate maps and L1 spectra, measured with the LFC wavelength solutions of the Zemax sim cals."""

import numpy as np

from hispecdrp import datamodels
from hispecdrp.primitives.utils.ccf.line_masks import make_line_mask_from_template
from hispecdrp.simulations.e2e import run_e2e_sim_stellar_rv
from hispecdrp.simulations.simulate_level0 import simulate_L0
from hispecdrp.simulations.simulate_level1 import simulate_L1


# Ten injected RVs from -20 to +20 km/s, in m/s.
VEL_STAR = np.linspace(-20.0e3, 20.0e3, 10)


def recover_rvs_L0(zemax_cals, template):
    """
    Returns the RVs in m/s recovered from noiseless L0 rate maps of a PHOENIX star at each of ``VEL_STAR``.

    The light is placed on the detector with the Zemax model's own wavelengths and rendered with
    the Zemax PSFs, without the throughput. Stage 1 extracts it and gives it the
    ``lfc_wavesol_L0`` with ``set_wavesol``, and Stage 2 blaze-corrects with the Zemax fiberflat,
    with its lamp spectrum divided out, and measures the RV with the PHOENIX mask of the same star
    and the primitive's default line cuts.
    """
    cals = zemax_cals["BSPEC"]
    line_mask = make_line_mask_from_template(template)
    rv = np.zeros(len(VEL_STAR))
    for i, vel_star in enumerate(VEL_STAR):
        model_L0 = simulate_L0(
            "BSPEC",
            template=template,
            mag_vega=8.0,
            filter_band="J",
            vel_target=vel_star,
            wavesol=None,
            include_throughput=False,
        )
        stage1_params = {"set_wavesol": {"wavesol": cals["lfc_wavesol_L0"]}}
        stage2_params = {
            "sky_sub": {"run": False},
            "stellar_rv": {
                "mask": line_mask,
                "rvsys": 0.0,
                "ccf_input_velocity": vel_star,
                "do_fibers": ["1"],
            },
        }
        products = run_e2e_sim_stellar_rv(
            model_L0,
            stage1_params=stage1_params,
            stage2_params=stage2_params,
            save_result=False,
        )
        rv[i] = products["L2"].rvccfavg_fib1["RV"][0]
    return rv


def recover_rvs_L1(zemax_cals, template):
    """
    Returns the RVs in m/s recovered from noiseless L1 spectra of a PHOENIX star at each of ``VEL_STAR``.

    The light is placed with ``zemax_wavesol`` and convolved with the Zemax eLSF, without the
    blaze or the throughput. The fiber 1 wavelengths are then replaced by those of
    ``lfc_wavesol_L1``, and Stage 2 blaze-corrects with ``pixel_width_fiberflat`` and measures
    the RV with the PHOENIX mask of the same star and the primitive's default line cuts.
    """
    cals = zemax_cals["BSPEC"]
    wavesol = datamodels.open(cals["lfc_wavesol_L1"])
    line_mask = make_line_mask_from_template(template)
    rv = np.zeros(len(VEL_STAR))
    for i, vel_star in enumerate(VEL_STAR):
        model_L1, _ = simulate_L1(
            "BSPEC",
            template=template,
            mag_vega=8.0,
            filter_band="J",
            vel_target=vel_star,
            wavesol=cals["zemax_wavesol"],
            include_blaze=False,
            include_throughput=False,
        )
        wave = model_L1.wave_fib1
        for row, order in enumerate(model_L1.make_order_vec()):
            wave[row] = wavesol.wave_fib1[wavesol.order_index(order)]
        model_L1.wave_fib1 = wave
        stage2_params = {
            "sky_sub": {"run": False},
            "blaze_corr": {
                "fiberflat": cals["pixel_width_fiberflat"],
                "remove_lamp_spectrum": False,
            },
            "stellar_rv": {
                "mask": line_mask,
                "rvsys": 0.0,
                "ccf_input_velocity": vel_star,
                "do_fibers": ["1"],
            },
        }
        products = run_e2e_sim_stellar_rv(model_L1, stage2_params=stage2_params, save_result=False)
        rv[i] = products["L2"].rvccfavg_fib1["RV"][0]
    return rv


def test_rv_recovery_L0_4000K(zemax_cals):
    """Checks that the RVs recovered from L0 rate maps of a 4000 K star scatter by less than 1 cm/s about the injected ones."""
    rv = recover_rvs_L0(zemax_cals, {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0})
    assert np.std(VEL_STAR - rv) < 0.01


def test_rv_recovery_L1_3000K(zemax_cals):
    """Checks that the RVs recovered from a 3000 K star scatter by less than 1 cm/s about the injected ones."""
    rv = recover_rvs_L1(zemax_cals, {"teff": 3000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0})
    assert np.std(VEL_STAR - rv) < 0.01


def test_rv_recovery_L1_4000K(zemax_cals):
    """Checks that the RVs recovered from a 4000 K star scatter by less than 1 cm/s about the injected ones."""
    rv = recover_rvs_L1(zemax_cals, {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0})
    assert np.std(VEL_STAR - rv) < 0.01
