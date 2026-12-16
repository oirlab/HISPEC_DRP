import numpy as np
import scipy.constants

from hispecdrp import Stage1Pipeline, datamodels
from hispecdrp.pipelines import ProcessHCLPipeline
from hispecdrp.simulations.simulate_cals import make_hcl_L0


def test_process_hcl_pipeline(zemax_cals):
    """Checks that one noiseless HCL frame in all three fibers gives one HCL wavesol that agrees with
    the Zemax wavesol."""
    spectrograph = 'RSPEC'
    cals = zemax_cals[spectrograph]
    hcl_model_L0 = make_hcl_L0(spectrograph)
    hcl_models_L1 = Stage1Pipeline.call(
        [hcl_model_L0],
        save_result=False,
        primitives={
            'spec_extract': {
                'tracepos': cals['tracepos'],
                'traceprof': cals['traceprof'],
            },
            'set_wavesol': {
                'wavesol': cals['zemax_wavesol'],
            },
        },
    )

    result = ProcessHCLPipeline.call(
        hcl_models_L1,
        primitives={
            'register_wave_cal': {'run': False},
            'blaze_corr': {'fiberflat': cals['fiberflat']},
        },
        save_result=False,
    )

    # All three fibers carry the HCL, so they form one group with one wavesol.
    assert len(result['wavesol']) == 1
    wavesol_model = result['wavesol'][0]
    assert isinstance(wavesol_model, datamodels.HCLWavesolModel)
    assert wavesol_model.meta.cal_type == 'hcl_wavesol'

    # The HCL wavelengths agree with the Zemax wavesol the L1s were simulated and set with. The
    # light of the Zemax PSFs lands up to ~0.07 px from the Zemax trace, which shifts the measured
    # wavelengths by up to ~70 m/s in RSPEC.
    DV_LIMIT = 80.0  # m/s
    zemax_wavesol = datamodels.open(cals['zemax_wavesol'])
    for fiber in (1, 2, 3):
        dv = (wavesol_model.wave[fiber] / zemax_wavesol.wave[fiber] - 1) * scipy.constants.c
        assert np.nanmedian(np.abs(dv)) < DV_LIMIT
