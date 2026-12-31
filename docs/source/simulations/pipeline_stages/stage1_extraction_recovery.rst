Stage 1 Extraction Recovery
===========================

The Stage 1 recovery test checks that a simulated rate map is extracted back
to the spectrum that was painted on the detector. The star is a PHOENIX model.
A ramp is fitted by Stage 0, and Stage 1 extracts the recovered L0 with the
default box method and a 10-pixel aperture.

.. raw:: html

   <p class="download-notebook">
     <a class="download-notebook-btn"
        href="../../_static/notebooks/stage1_extraction_recovery.ipynb"
        data-notebook-download="stage1_extraction_recovery.ipynb"
        download="stage1_extraction_recovery.ipynb">Download as notebook</a>
   </p>

Setup
-----

Replace ``/path/to/test_data/stage1_extraction_recovery`` with an absolute
directory outside this repository.

.. code-block:: python

   import os
   from pathlib import Path

   OUT = Path("/path/to/test_data/stage1_extraction_recovery")
   OUT.mkdir(parents=True, exist_ok=True)
   os.environ.setdefault("HISPECDRP_CACHE", str(OUT / "cache"))
   os.environ.setdefault("KOA_CALIBRATION_CACHE", str(OUT / "koa_calibration_cache"))
   os.environ["HISPECDRP_KOA_CONNECT_REMOTE"] = "false"
   print("OUT", OUT)
   print("HISPECDRP_CACHE", os.environ["HISPECDRP_CACHE"])

.. code-block:: python

   import numpy as np

   from hispecdrp import Stage0Pipeline, Stage1Pipeline, datamodels
   from hispecdrp.datamodels.dqflags import DQ_FLAGS
   from hispecdrp.simulations.plotting.stage1_extraction_noise import plot_extraction_pull_histogram
   from hispecdrp.simulations.simulate_cals import get_zemax_sim_cal_paths
   from hispecdrp.simulations.simulate_level1 import simulate_L1
   from hispecdrp.simulations.simulate_ramp import simulate_ramp

   SPECTROGRAPH = "BSPEC"
   FIBER = 1
   TEMPLATE = {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}
   DO_NOT_USE = int(DQ_FLAGS["DO_NOT_USE"])
   cals = get_zemax_sim_cal_paths(SPECTROGRAPH)
   gain = datamodels.open(cals["gain"])
   detflat = datamodels.open(cals["detflat"])
   bias = datamodels.open(cals["bias"])
   dark = datamodels.open(cals["dark"])
   rn = datamodels.open(cals["rn"])

   ramp, _ = simulate_ramp(
       spectrograph=SPECTROGRAPH,
       template=TEMPLATE,
       mag_vega=8.0,
       filter_band="J",
       n_reads=10,
       wavesol=None,
       fibers={FIBER: "science"},
       gain=gain.gain,
       flat=detflat.flat,
       bias=bias.bias,
       ktc_noise=bias.ktc,
       dark=dark.rate,
       read_noise=rn.rn,
       seed=0,
   )
   l0 = Stage0Pipeline.call(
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
       output_dir=str(OUT),
       save_result=False,
   )
   l1 = Stage1Pipeline.call(
       l0,
       primitives={
           "spec_extract": {
               "tracepos": cals["tracepos"],
               "traceprof": cals["traceprof"],
               "method": "box",
               "extraction_aperture": 10.0,
               "do_fibers": [FIBER],
           },
           "set_wavesol": {"wavesol": cals["zemax_wavesol"]},
       },
       output_dir=str(OUT),
       save_result=False,
   )
   truth_l1, _ = simulate_L1(
       spectrograph=SPECTROGRAPH,
       template=TEMPLATE,
       mag_vega=8.0,
       filter_band="J",
       wavesol=cals["zemax_wavesol"],
       lsf="zemax",
       fibers={FIBER: "science"},
       meta={
           "datetime_obs": l0.meta.datetime_obs,
           "target_barycentric_velocity": float(l0.meta.target_barycentric_velocity or 0.0),
       },
   )
   spec = np.asarray(l1.spec_uncal_fib1, dtype=float)
   err = np.asarray(l1.spec_uncal_err_fib1, dtype=float)
   dq = np.asarray(l1.spec_uncal_dq_fib1, dtype=np.uint32)
   truth = np.asarray(truth_l1.spec_uncal_fib1, dtype=float)
   good = (
       np.isfinite(spec) & np.isfinite(err) & np.isfinite(truth)
       & (err > 0) & (truth > 0) & ((dq & DO_NOT_USE) == 0)
   )
   good[:, :200] = False
   good[:, -200:] = False
   pulls = (spec[good] - truth[good]) / err[good]
   print(
       f"median extracted/truth={np.median(spec[good]/truth[good]):.5f}  "
       f"mean pull={np.mean(pulls):.4f}  std pull={np.std(pulls):.4f}"
   )
   plot_extraction_pull_histogram(
       pulls,
       title="Stage 1 box extract vs LSF-convolved truth",
       xlabel=r"$(extracted - truth) / err$",
       display=False,
       savefig=OUT / "stage1_box_lsf_truth_pull.png",
   )

Truth spectrum
--------------

Extraction returns the spectrum after the instrument has dispersed each line.
The comparison spectrum is therefore the LSF-convolved L1 from
:func:`~hispecdrp.simulations.simulate_level1.simulate_L1`, made with the
``zemax_wavesol`` and ``lsf='zemax'``, in e-/s per pixel, with the blaze and
the throughput still applied. The unconvolved PHOENIX spectrum is not the
reference for this test.

Pulls
-----

On interior pixels that are finite, have a positive extracted error, and are
not flagged ``DO_NOT_USE``, the pull is

.. math::

   ({\rm extracted} - {\rm truth}) / {\rm err}.

The default 10-pixel box captures the flux inside that window. A few tenths of
a percent of the fiber profile lies outside the aperture, so the extracted
spectrum sits slightly below the full-pixel LSF truth. The histogram still
tests whether the extracted errors describe the scatter about that extracted
flux.

The Stage 1 extraction uses the Zemax ``tracepos`` and ``traceprof`` and sets
the ``zemax_wavesol``.

.. figure:: ../../_static/images/simulations/stage1_box_lsf_truth_pull.png
   :alt: Histogram of Stage 1 extraction pulls compared with a Gaussian
   :width: 100%

   Expected Stage 1 pull histogram from the example above. The extracted
   spectrum sits slightly below the LSF truth, and the pulls are close to a
   Gaussian of width 1.
