"""Tests for ``CoaddFramesPrimitive``."""

import numpy as np

from hispecdrp import CoaddFramesPrimitive, datamodels


def test_coadd_frames_primitive():
    """Checks that coadding noisy rate maps of a constant rate gives the rate within the
    coadded errors, and that sigma clipping rejects a cosmic ray in one frame.
    """

    np.random.seed(1)

    # Noisy rate maps of a constant rate
    Nframes = 5
    shape = (64, 64)
    rate = 1.0
    sigma_rnoise = 0.1
    sigma_poisson = 0.1
    sigma = np.sqrt(sigma_rnoise**2 + sigma_poisson**2)
    data_true = np.full(shape, rate, dtype=np.float32)
    input_models = []
    for _ in range(Nframes):
        model = datamodels.L0Model()
        model.rate_var_rnoise = np.full(shape, sigma_rnoise**2, dtype=np.float32)
        model.rate_var_poisson = np.full(shape, sigma_poisson**2, dtype=np.float32)
        model.rate_err = np.sqrt(model.rate_var_rnoise + model.rate_var_poisson)
        model.rate = np.random.normal(loc=data_true, scale=sigma).astype(np.float32)
        model.dq = np.zeros(shape, dtype=np.uint32)
        model.mid_time = np.ones(shape, dtype=np.float64)
        model.generate_filename()
        input_models.append(model)

    model_coadded = CoaddFramesPrimitive.call(input_models, save_result=False)[0]

    rel_residuals = np.abs(model_coadded.rate - data_true) / model_coadded.rate_err
    assert np.sum(rel_residuals > 5) == 0
    confidence_level = np.sum(rel_residuals < 1) / np.size(rel_residuals)
    assert abs(confidence_level - 0.683) < 0.1
    assert len(model_coadded.data_ancestors) == Nframes

    # A cosmic ray in one frame is clipped
    input_models[2].rate[10, 20] = 100.0
    model_coadded = CoaddFramesPrimitive.call(
        input_models,
        do_sigma_clip=True,
        sigma_thresh_low=4.0,
        sigma_thresh_high=4.0,
        save_result=False,
    )[0]

    rel_residuals = np.abs(model_coadded.rate - data_true) / model_coadded.rate_err
    assert np.sum(rel_residuals > 5) == 0
    confidence_level = np.sum(rel_residuals < 1) / np.size(rel_residuals)
    assert abs(confidence_level - 0.683) < 0.1
