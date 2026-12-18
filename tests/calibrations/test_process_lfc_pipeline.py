import numpy as np
import scipy.constants

from hispecdrp import ProcessLFCPipeline, Stage1Pipeline, datamodels
from hispecdrp.simulations.simulate_cals import add_noise_L0, make_lfc_L0


def test_process_lfc_pipeline(zemax_cals):

    spectrograph = "RSPEC"
    cals = zemax_cals[spectrograph]
    Nframes = 3
    do_fibers = [1, 2, 3]
    lfc_model_L0 = make_lfc_L0(spectrograph, do_fibers=do_fibers)
    lfc_models_L0 = [add_noise_L0(lfc_model_L0, copy=True, max_snr=200) for i in range(Nframes)]

    lfc_models_L1 = Stage1Pipeline.call(
        lfc_models_L0,
        save_result=False,
        primitives={
            "spec_extract": {
                "tracepos": cals["tracepos"],
                "traceprof": cals["traceprof"],
            },
            "set_wavesol": {
                "wavesol": cals["zemax_wavesol"],
            },
        },
    )

    result, pipe = ProcessLFCPipeline.call(
        lfc_models_L1,
        primitives={
            "register_wave_cal": {"run": False},
            "register_lsf_cal": {"run": False},
            "blaze_corr": {"fiberflat": cals["fiberflat"]},
        },
        save_result=False,
        return_instance=True,
    )

    # All three fibers carry the LFC, so they form one group with one wavesol and one LSF
    assert len(result["wavesol"]) == 1
    assert len(result["lsf"]) == 1
    wavesol_model = result["wavesol"][0]
    lsf_model = result["lsf"][0]
    assert isinstance(wavesol_model, datamodels.LFCWavesolModel)
    assert wavesol_model.meta.cal_type == "lfc_wavesol"
    assert isinstance(lsf_model, datamodels.GaussianLSFModel)
    assert lsf_model.meta.cal_type == "lsf"

    # RMS of the line residuals about the wavelength solution, per fiber
    fit_results = pipe.lfc_wavesol.fit_results
    assert len(fit_results) == 3
    # Limit on the RMS of the line residuals about the wavelength solution, per fiber (m/s)
    RMS_LIMIT = 10.0  # m/s
    for fiber, fit_result in zip(
        range(lfc_models_L1[0].num_fibers),
        fit_results,
    ):
        residuals_vel = np.asarray(fit_result["residuals_vel"])[fit_result["good"]]
        assert len(residuals_vel) > 4000
        rms = np.sqrt(np.mean(residuals_vel**2))
        assert rms < RMS_LIMIT, f"Fiber {fiber} line residual RMS {rms} m/s >= {RMS_LIMIT} m/s"

    # The LFC wavelengths agree with the Zemax wavesol the L1s were simulated and set with. The
    # light of the Zemax PSFs lands up to ~0.07 px from the Zemax trace, which shifts the measured
    # wavelengths by up to ~70 m/s in RSPEC.
    DV_LIMIT = 80.0  # m/s
    zemax_wavesol = datamodels.open(cals["zemax_wavesol"])
    for fiber in do_fibers:
        dv = (wavesol_model.wave[fiber] / zemax_wavesol.wave[fiber] - 1) * scipy.constants.c
        assert np.nanmedian(np.abs(dv)) < DV_LIMIT
