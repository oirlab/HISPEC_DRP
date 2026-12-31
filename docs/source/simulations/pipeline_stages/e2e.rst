End to End Simulations
======================

An end to end simulation makes a simulated exposure and reduces it with the HISPEC pipelines to
recover the stellar RV. :func:`~hispecdrp.simulations.e2e.run_e2e_sim_stellar_rv` takes a
simulated ramp, L0 or L1 and runs the stages that apply to it:

* a ramp from :doc:`/simulations/generating/simulate_ramp` goes through Stage 0, 1 and 2;
* an L0 from :doc:`/simulations/generating/simulate_L0` goes through Stage 1 and 2;
* an L1 from :doc:`/simulations/generating/simulate_L1` goes through Stage 2.

It returns the products in a dict with the keys ``'L0'``, ``'L1'`` and ``'L2'``, for the stages
that ran. Every stage uses the :doc:`/simulations/calibrations/zemax_calibrations` by default, so the star must be
simulated with the Zemax model's wavelengths: ``wavesol=None`` for a ramp or an L0, and
``wavesol=cals['zemax_wavesol']`` for an L1.

The examples below simulate a 4000 K star alone in fiber 1 at 1000 m/s. With no sky fiber, sky
subtraction is skipped with ``'sky_sub': {'run': False}``. They all use this setup:

.. raw:: html

   <p class="download-notebook">
     <a class="download-notebook-btn"
        href="../../_static/notebooks/e2e.ipynb"
        data-notebook-download="e2e.ipynb"
        download="e2e.ipynb">Download as notebook</a>
   </p>

Replace ``/path/to/test_data/e2e`` with an absolute directory outside this repository.

.. code-block:: python

   import os
   from pathlib import Path

   OUT = Path("/path/to/test_data/e2e")
   OUT.mkdir(parents=True, exist_ok=True)
   os.environ.setdefault("HISPECDRP_CACHE", str(OUT / "cache"))
   os.environ.setdefault("KOA_CALIBRATION_CACHE", str(OUT / "koa_calibration_cache"))
   os.environ["HISPECDRP_KOA_CONNECT_REMOTE"] = "false"
   print("OUT", OUT)
   print("HISPECDRP_CACHE", os.environ["HISPECDRP_CACHE"])

.. code-block:: python

   from hispecdrp import datamodels
   from hispecdrp.primitives.utils.ccf.line_masks import make_line_mask_from_template
   from hispecdrp.simulations.e2e import run_e2e_sim_stellar_rv
   from hispecdrp.simulations.simulate_cals import get_zemax_sim_cal_paths
   from hispecdrp.simulations.simulate_level0 import simulate_L0
   from hispecdrp.simulations.simulate_level1 import simulate_L1
   from hispecdrp.simulations.simulate_ramp import simulate_ramp

   template = {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}
   mask = make_line_mask_from_template(template)
   cals = get_zemax_sim_cal_paths("BSPEC")

Stage 0, 1 and 2 from a ramp
----------------------------

The ramp is read out with the detector calibrations of the Zemax calibrations, which Stage 0 then
uses to fit it.

.. code-block:: python

   gain = datamodels.open(cals['gain'])
   detflat = datamodels.open(cals['detflat'])
   bias = datamodels.open(cals['bias'])
   dark = datamodels.open(cals['dark'])
   rn = datamodels.open(cals['rn'])

   ramp, _ = simulate_ramp(
       spectrograph="BSPEC",
       template=template,
       mag_vega=8.0,
       filter_band="J",
       vel_target=1000.0,
       n_reads=10,
       wavesol=None,
       fibers={1: "science"},
       gain=gain.gain,
       flat=detflat.flat,
       bias=bias.bias,
       ktc_noise=bias.ktc,
       dark=dark.rate,
       read_noise=rn.rn,
       seed=0,
   )

   products = run_e2e_sim_stellar_rv(
       ramp,
       stage2_params={"sky_sub": {"run": False}, "stellar_rv": {"mask": mask}},
       output_dir=str(OUT),
       save_result=False,
   )
   rv_table = products['L2'].rvccfavg_fib1
   print(rv_table['RV'][0], rv_table['RV_ERR'][0])

Stage 1 and 2 from an L0
------------------------

.. code-block:: python

   model_L0 = simulate_L0(
       spectrograph="BSPEC",
       template=template,
       mag_vega=8.0,
       filter_band="J",
       vel_target=1000.0,
       max_snr=300,
       wavesol=None,
       fibers={1: "science"},
       seed=0,
   )

   products = run_e2e_sim_stellar_rv(
       model_L0,
       stage2_params={"sky_sub": {"run": False}, "stellar_rv": {"mask": mask}},
       output_dir=str(OUT),
       save_result=False,
   )
   rv_table = products['L2'].rvccfavg_fib1
   print(rv_table['RV'][0], rv_table['RV_ERR'][0])

Stage 2 from an L1
------------------

.. code-block:: python

   model_L1, _ = simulate_L1(
       spectrograph="BSPEC",
       template=template,
       mag_vega=8.0,
       filter_band="J",
       vel_target=1000.0,
       max_snr=300,
       wavesol=cals["zemax_wavesol"],
       lsf=cals["lsf"],
       fibers={1: "science"},
       seed=0,
   )

   products = run_e2e_sim_stellar_rv(
       model_L1,
       stage2_params={"sky_sub": {"run": False}, "stellar_rv": {"mask": mask}},
       output_dir=str(OUT),
       save_result=False,
   )
   rv_table = products['L2'].rvccfavg_fib1
   print(rv_table['RV'][0], rv_table['RV_ERR'][0])

Custom Pipeline Parameters
--------------------------

``stage0_params``, ``stage1_params`` and ``stage2_params`` map each primitive of that pipeline to
its parameters, given on top of the defaults. A calibration given there replaces only that
default. "Using Zemax Calibrations" in :doc:`/simulations/calibrations/zemax_calibrations` lists the defaults and shows how
to measure with an LFC wavelength solution in place of the ``zemax_wavesol``.
