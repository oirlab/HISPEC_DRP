"""Tests for the blaze correction primitive."""

import numpy as np

from hispecdrp import BlazeCorrectionPrimitive, datamodels
from hispecdrp.primitives.blaze_correction.blaze_correction_primitive import lamp_spectrum_shape
from hispecdrp.simulations.simulate_cals import LAMP_TEMPERATURE


def test_blaze_correction_primitive(zemax_cals):
    """Checks that the simulated fiberflat, with its lamp spectrum removed, flattens a spectrum shaped
    like the blaze and divides its error by the blaze and its variances by the blaze squared."""
    fiberflat = datamodels.open(zemax_cals["BSPEC"]["fiberflat"])
    science = datamodels.L1Model(meta={"spectrograph": "BSPEC"})

    # The blaze is the fiberflat divided by the lamp spectrum, normalized to 1 at its peak in each order.
    # The science spectrum is 100 times the blaze, with an error of 1 and variances of 0.36 and 0.64 times it.
    for fiber in range(1, science.num_fibers + 1):
        blaze = fiberflat[fiber].spec / lamp_spectrum_shape(
            fiberflat[fiber].wave,
            temperature_k=LAMP_TEMPERATURE,
        )
        blaze /= np.nanmax(blaze, axis=1)[:, None]
        science[fiber].spec_uncal = 100 * blaze
        science[fiber].spec_uncal_err = blaze
        science[fiber].spec_uncal_var_rnoise = 0.36 * blaze**2
        science[fiber].spec_uncal_var_poisson = 0.64 * blaze**2

    output = BlazeCorrectionPrimitive.call(
        science,
        fiberflat=fiberflat,
        remove_lamp_spectrum=True,
        lamp_temperature_k=LAMP_TEMPERATURE,
        save_result=False,
    )

    for fiber in range(1, science.num_fibers + 1):
        np.testing.assert_allclose(output[fiber].spec, 100, rtol=1e-6)
        np.testing.assert_allclose(output[fiber].spec_err, 1, rtol=1e-6)
        np.testing.assert_allclose(output[fiber].spec_var_rnoise, 0.36, rtol=1e-6)
        np.testing.assert_allclose(output[fiber].spec_var_poisson, 0.64, rtol=1e-6)
