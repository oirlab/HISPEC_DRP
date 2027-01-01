import numpy as np
import scipy.constants

from hispecdrp import ProcessGasCellPipeline, Stage1Pipeline, datamodels
from hispecdrp.simulations.simulate_cals import add_noise_L0, make_gascell_L0


def test_process_gascell_pipeline(zemax_cals):

    # The gas cell is only used with RSPEC
    spectrograph = "RSPEC"
    cals = zemax_cals[spectrograph]
    Nframes = 3
    do_fibers = [1]
    gascell_model_L0 = make_gascell_L0(do_fibers=do_fibers)
    do_orders = gascell_model_L0.orders
    # A peak SNR of 60 in each L0 gives a peak SNR of about 200 per spectral pixel in the coadd of
    # the Nframes extracted spectra.
    gascell_models_L0 = [
        add_noise_L0(gascell_model_L0, copy=True, max_snr=60) for i in range(Nframes)
    ]

    gascell_models_L1 = Stage1Pipeline.call(
        gascell_models_L0,
        save_result=False,
        primitives={
            "spec_extract": {
                "tracepos": cals["tracepos"],
                "traceprof": cals["traceprof"],
                "do_fibers": do_fibers,
                "do_orders": do_orders,
            },
            "set_wavesol": {
                "wavesol": cals["zemax_wavesol"],
                "do_fibers": do_fibers,
                "do_orders": do_orders,
            },
        },
    )

    # The LSF comes from the LFC cals
    result, pipe = ProcessGasCellPipeline.call(
        gascell_models_L1,
        primitives={
            "register_wave_cal": {"run": False},
            "blaze_corr": {"fiberflat": cals["fiberflat"]},
            "gascell_wavesol": {
                "lsf": cals["lsf"],
                "continuum_deg_intra_order": 1,
                "wave_deg_intra_order": 6,
                "wave_deg_inter_order": 6,
                "fts_resolution": False,
            },
        },
        save_result=False,
        return_instance=True,
    )

    # The gas cell fibers form one group with one wavesol
    assert len(result) == 1
    wavesol_model = result[0]
    assert isinstance(wavesol_model, datamodels.GasCellWavesolModel)
    assert wavesol_model.meta.cal_type == "gascell_wavesol"

    # The Zemax wavesol the L1s were simulated and set with is the truth
    zemax_wavesol = datamodels.open(cals["zemax_wavesol"])

    fit_results = pipe.gascell_wavesol._output["fit_results"]
    assert len(fit_results) == len(do_fibers)
    use_pix = slice(4, -4)
    RED_CHI2_THRESH = 6.5
    RMS_THRESH = 80.0  # m/s
    for fiber, fit_result in zip(do_fibers, fit_results):
        # Fit converged
        assert fit_result["info"]["converged"], f"Fiber {fiber} fit did not converge"

        # Check each order
        for oi, order in enumerate(fit_result["orders"]):
            wave_gascell = wavesol_model.wave[fiber][wavesol_model.order_index(order)][use_pix]
            wave_zemax = zemax_wavesol.wave[fiber][zemax_wavesol.order_index(order)][use_pix]

            # Reduced chi2 for this order
            red_chi2 = fit_result["chi2_red_orders"][oi]
            assert red_chi2 < RED_CHI2_THRESH, (
                f"Fiber {fiber} order {order} reduced chi2 {red_chi2} >= {RED_CHI2_THRESH}"
            )

            # Check the accuracy relative to Zemax
            res_vel = (wave_gascell - wave_zemax) / wave_zemax * scipy.constants.c
            rms_vel = np.sqrt(np.mean(res_vel**2))
            assert rms_vel < RMS_THRESH, (
                f"Fiber {fiber} order {order} wavelength RMS vs. truth {rms_vel} m/s >= {RMS_THRESH} m/s"
            )
