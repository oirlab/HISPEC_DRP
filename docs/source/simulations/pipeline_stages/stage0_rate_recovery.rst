Stage 0 Rate Recovery
=====================

The Stage 0 recovery test checks that a simulated ramp is fitted back to the
rate map that was injected. The star is a PHOENIX model. The ramp is made with
:func:`~hispecdrp.simulations.simulate_ramp.simulate_ramp` and the detector
maps of the :doc:`/simulations/calibrations/zemax_calibrations`. Stage 0 then fits that ramp with the
same calibrations.

.. raw:: html

   <p class="download-notebook">
     <a class="download-notebook-btn"
        href="../../_static/notebooks/stage0_rate_recovery.ipynb"
        data-notebook-download="stage0_rate_recovery.ipynb"
        download="stage0_rate_recovery.ipynb">Download as notebook</a>
   </p>

Setup
-----

The default exposure is a 4000 K, log g 4.5, solar-metallicity star at J = 8
Vega, alone in fiber 1, read out for 10 reads. The light is placed with the
Zemax wavelengths (``wavesol=None``). The injected rate map is the noiseless
map from :func:`~hispecdrp.simulations.simulate_level0.make_rate_map` with the
same template, magnitude and barycentric velocity as the ramp.

Replace ``/path/to/test_data/stage0_rate_recovery`` with an absolute directory
outside this repository.

.. code-block:: python

   import os
   from pathlib import Path

   OUT = Path("/path/to/test_data/stage0_rate_recovery")
   OUT.mkdir(parents=True, exist_ok=True)
   os.environ.setdefault("HISPECDRP_CACHE", str(OUT / "cache"))
   os.environ.setdefault("KOA_CALIBRATION_CACHE", str(OUT / "koa_calibration_cache"))
   os.environ["HISPECDRP_KOA_CONNECT_REMOTE"] = "false"
   print("OUT", OUT)
   print("HISPECDRP_CACHE", os.environ["HISPECDRP_CACHE"])

.. code-block:: python

   from hispecdrp import Stage0Pipeline, datamodels
   from hispecdrp.simulations.plotting.stage0_rate_noise import (
       plot_stage0_rate_pull_histogram,
       summarize_stage0_rate_residuals,
   )
   from hispecdrp.simulations.simulate_cals import get_zemax_sim_cal_paths
   from hispecdrp.simulations.simulate_level0 import make_rate_map
   from hispecdrp.simulations.simulate_ramp import simulate_ramp

   SPECTROGRAPH = "BSPEC"
   TEMPLATE = {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}
   cals = get_zemax_sim_cal_paths(SPECTROGRAPH)
   gain = datamodels.open(cals["gain"])
   detflat = datamodels.open(cals["detflat"])
   bias = datamodels.open(cals["bias"])
   dark = datamodels.open(cals["dark"])
   rn = datamodels.open(cals["rn"])

   sim_kw = dict(
       spectrograph=SPECTROGRAPH,
       template=TEMPLATE,
       mag_vega=8.0,
       filter_band="J",
       wavesol=None,
       fibers={1: "science"},
   )
   ramp, _ = simulate_ramp(
       **sim_kw,
       n_reads=10,
       gain=gain.gain,
       flat=detflat.flat,
       bias=bias.bias,
       ktc_noise=bias.ktc,
       dark=dark.rate,
       read_noise=rn.rn,
       seed=0,
   )
   truth_rate, _, _ = make_rate_map(
       **sim_kw,
       vel_bc=float(ramp.meta.target_barycentric_velocity or 0.0),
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
   summary = summarize_stage0_rate_residuals(
       l0.rate, l0.rate_err, truth_rate, dq=l0.dq, error_mode="fit"
   )
   print(summary)
   plot_stage0_rate_pull_histogram(
       l0.rate,
       l0.rate_err,
       truth_rate,
       dq=l0.dq,
       error_mode="fit",
       title="Stage 0 rate (recovered vs simulated)",
       savefig=OUT / "stage0_rate_pull.png",
       display=False,
   )

Pulls
-----

On pixels that are finite, have a positive ``rate_err``, and are not flagged,
the pull is

.. math::

   ({\rm rate} - {\rm truth}) / {\rm rate\_err}.

The histogram of those pulls is compared with a Gaussian. A well-calibrated
Stage 0 fit is close to N(0, 1). The Stage 0 detector calibrations used here
are the constant Zemax maps, not reduced calibration spectra.

.. figure:: ../../_static/images/simulations/stage0_rate_pull.png
   :alt: Histogram of Stage 0 rate pulls compared with a Gaussian
   :width: 100%

   Expected Stage 0 pull histogram from the example above. The recovered rates
   follow N(0.006, 0.994), close to N(0, 1).
