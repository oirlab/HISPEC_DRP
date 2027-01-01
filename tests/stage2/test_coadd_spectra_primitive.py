"""Tests for ``CoaddSpectraPrimitive``."""

import numpy as np

from hispecdrp import CoaddSpectraPrimitive, datamodels


def test_coadd_spectra_primitive():
    """Checks that coadding three spectra gives their inverse-variance weighted mean, its error,
    the combined variances and the mean mid-time."""

    # Three fiber 1 spectra of 1, 2 and 4 with errors of 1, 2 and 2, variances of 0.36 and 0.64
    # times the error squared, and mid-times of 1, 2 and 3.
    models = []
    for value, err, mid_time in ((1.0, 1.0, 1.0), (2.0, 2.0, 2.0), (4.0, 2.0, 3.0)):
        model = datamodels.L2Model(meta={"spectrograph": "BSPEC"})
        shape = (len(model.orders), 64)
        model[1].spec = np.full(shape, value, dtype=np.float32)
        model[1].spec_err = np.full(shape, err, dtype=np.float32)
        model[1].spec_var_rnoise = np.full(shape, 0.36 * err**2, dtype=np.float32)
        model[1].spec_var_poisson = np.full(shape, 0.64 * err**2, dtype=np.float32)
        model[1].spec_dq = np.zeros(shape, dtype=np.uint32)
        model[1].mid_time = np.full(shape, mid_time)
        model.generate_filename()
        models.append(model)

    output = CoaddSpectraPrimitive.call(models, do_fibers=[1], save_result=False)

    # The weights are 1 / err² = 1, 1/4 and 1/4, which sum to 1.5.
    np.testing.assert_allclose(output[1].spec, (1 + 2 / 4 + 4 / 4) / 1.5, rtol=1e-6)
    np.testing.assert_allclose(output[1].spec_err, 1 / np.sqrt(1.5), rtol=1e-6)
    np.testing.assert_allclose(output[1].spec_var_rnoise, 0.36 / 1.5, rtol=1e-6)
    np.testing.assert_allclose(output[1].spec_var_poisson, 0.64 / 1.5, rtol=1e-6)
    np.testing.assert_allclose(output[1].mid_time, 2.0)
