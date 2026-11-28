import numpy as np
import pytest
import scipy.constants

from hispecdrp import Stage1Pipeline, datamodels
from hispecdrp.pipelines import ProcessHCLPipeline
from hispecdrp.simulations.simulate_cals import get_sim_cal, make_hcl_L0


@pytest.mark.cal_db
def test_process_hcl_pipeline():
    """One noiseless HCL frame in all three fibers gives one HCL wavesol that agrees with the LFC wavesol."""
    spectrograph = 'RSPEC'
    hcl_model_L0 = make_hcl_L0(spectrograph)
    hcl_models_L1 = Stage1Pipeline.call([hcl_model_L0], save_result=False)

    result = ProcessHCLPipeline.call(
        hcl_models_L1,
        primitives={'register_wave_cal': {'run': False}},
        save_result=False,
    )

    # All three fibers carry the HCL, so they form one group with one wavesol.
    assert len(result['wavesol']) == 1
    wavesol_model = result['wavesol'][0]
    assert isinstance(wavesol_model, datamodels.HCLWavesolModel)
    assert wavesol_model.meta.cal_type == 'hcl_wavesol'

    # The HCL wavelengths agree with the cal DB's LFC wavesol (median ~5 m/s for RSPEC).
    lfc_wavesol = get_sim_cal('lfc_wavesol', spectrograph)
    for fiber in (1, 2, 3):
        wave_hcl = getattr(wavesol_model, f'wave_fib{fiber}')
        wave_lfc = getattr(lfc_wavesol, f'wave_fib{fiber}')
        dv = (wave_hcl / wave_lfc - 1) * scipy.constants.c
        assert np.nanmedian(np.abs(dv)) < 20.0
