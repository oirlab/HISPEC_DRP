import numpy as np
import pytest
from astropy import units as u

from hispecdrp import Stage0Pipeline, datamodels
from hispecdrp.simulations.simulate_level0 import make_rate_map
from hispecdrp.simulations.simulate_ramp import simulate_ramp

# Three BSPEC orders spread across the band, to keep the simulation fast.
ORDERS = [114, 130, 146]


@pytest.mark.cal_db
def test_simulate_ramp(tmp_path):
    """Stage 0 on a simulated ramp gives back the noiseless rate map it was made from, within its errors."""
    template_wave = np.linspace(0.8, 1.5, 10_000) * u.micron
    template = np.ones_like(template_wave.value) * u.erg / u.s / u.cm**2 / u.AA

    max_snr = 100
    readtime = 1.7
    ramp, cals = simulate_ramp(
        spectrograph='BSPEC',
        template=(template_wave, template),
        mag_vega=4.0,
        filter_band='J',
        orders=ORDERS,
        max_snr=max_snr,
        readtime=readtime,
        seed=0,
    )
    rate, peak_rate_fib1, _ = make_rate_map(
        spectrograph='BSPEC',
        template=(template_wave, template),
        mag_vega=4.0,
        filter_band='J',
        orders=ORDERS,
    )

    # The ramp has just enough reads for the brightest fiber 1 pixel to collect max_snr**2 electrons.
    assert isinstance(ramp, datamodels.RampModel)
    assert ramp.data.dtype == np.uint16
    assert ramp.data.shape[1:] == rate.shape
    n_reads = ramp.data.shape[0]
    assert (n_reads - 1) * readtime >= max_snr**2 / peak_rate_fib1 > (n_reads - 2) * readtime
    assert ramp.meta.exposure_time == pytest.approx((n_reads - 1) * readtime)
    assert set(cals) == {'gain', 'detflat', 'bias', 'dark', 'rn'}

    # Stage 0 with the same cal DB, whose nonlinearity cal is a straight line like the simulated reads.
    model_L0 = Stage0Pipeline.call(ramp, output_dir=tmp_path, save_result=False)
    assert model_L0.meta.object_fiber1 == 'SCIENCE'

    # In the bright pixels, the fitted rate scatters about the input rate by its own error.
    bright = (rate > 0.5 * rate.max()) & (model_L0.dq == 0)
    pulls = (model_L0.rate[bright] - rate[bright]) / model_L0.rate_err[bright]
    assert bright.sum() > 10_000
    assert abs(np.median(pulls)) < 0.05
    assert 0.95 < np.std(pulls) < 1.05
