"""Tests for ``simulate_ramp``."""

from astropy import units as u
import numpy as np
import pytest

from hispecdrp import Stage0Pipeline, datamodels
from hispecdrp.simulations.simulate_level0 import make_rate_map
from hispecdrp.simulations.simulate_ramp import simulate_ramp


# Three BSPEC orders spread across the band, to keep the simulation fast.
ORDERS = [114, 130, 146]


def test_simulate_ramp(zemax_cals):
    """Checks that Stage 0 on a simulated ramp gives back the noiseless rate map it was made from, within its errors."""
    cals = zemax_cals["BSPEC"]
    gain = datamodels.open(cals["gain"])
    detflat = datamodels.open(cals["detflat"])
    bias = datamodels.open(cals["bias"])
    dark = datamodels.open(cals["dark"])
    rn = datamodels.open(cals["rn"])

    template_wave = np.linspace(0.8, 1.5, 10_000) * u.micron
    template = np.ones_like(template_wave.value) * u.erg / u.s / u.cm**2 / u.AA

    # The ramp is read out with the detector cals that Stage 0 then removes.
    max_snr = 100
    readtime = 1.7
    ramp, _ = simulate_ramp(
        spectrograph="BSPEC",
        template=(template_wave, template),
        mag_vega=4.0,
        filter_band="J",
        orders=ORDERS,
        max_snr=max_snr,
        readtime=readtime,
        wavesol=None,
        gain=gain.gain,
        flat=detflat.flat,
        bias=bias.bias,
        ktc_noise=bias.ktc,
        dark=dark.rate,
        read_noise=rn.rn,
        seed=0,
    )
    rate, peak_rate_fib1, _, _ = make_rate_map(
        spectrograph="BSPEC",
        template=(template_wave, template),
        mag_vega=4.0,
        filter_band="J",
        orders=ORDERS,
        wavesol=None,
    )

    # The ramp has just enough reads for the brightest fiber 1 pixel to collect max_snr**2 electrons.
    assert isinstance(ramp, datamodels.RampModel)
    assert ramp.data.dtype == np.uint16
    assert ramp.data.shape[1:] == rate.shape
    Nreads = ramp.data.shape[0]
    assert (Nreads - 1) * readtime >= max_snr**2 / peak_rate_fib1 > (Nreads - 2) * readtime
    assert ramp.meta.exposure_time == pytest.approx((Nreads - 1) * readtime)

    # Stage 0 with the same cals, whose nonlinearity cal is a straight line like the simulated reads.
    model_L0 = Stage0Pipeline.call(
        ramp,
        primitives={
            "dq_init": {"dq": cals["dq"]},
            "saturation_check": {"saturation": cals["saturation"]},
            "bias_sub": {"bias": cals["bias"]},
            "nonlin_corr": {"nonlin": cals["nonlin"]},
            "jump_detec": {"gain": cals["gain"], "rn": cals["rn"]},
            "ramp_fit": {"gain": cals["gain"], "rn": cals["rn"]},
            "dark_sub": {"dark": cals["dark"]},
            "gain_corr": {"gain": cals["gain"]},
            "detflat_corr": {"detflat": cals["detflat"]},
        },
        save_result=False,
    )
    assert model_L0.meta.object_fiber1 == "SCIENCE"

    # In the bright pixels, the fitted rate scatters about the input rate by its own error.
    bright = (rate > 0.5 * rate.max()) & (model_L0.dq == 0)
    pulls = (model_L0.rate[bright] - rate[bright]) / model_L0.rate_err[bright]
    assert bright.sum() > 10_000
    assert abs(np.median(pulls)) < 0.05
    assert 0.95 < np.std(pulls) < 1.05
