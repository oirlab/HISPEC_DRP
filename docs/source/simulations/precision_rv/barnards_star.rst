Barnard's Star PRV Example
==========================

This example simulates BSPEC observations of a PHOENIX star with parameters
close to Barnard's star and reduces them with the current simulation and
pipeline methods.

.. raw:: html

   <p class="download-notebook">
     <a class="download-notebook-btn"
        href="../../_static/notebooks/barnards_star_prv.ipynb"
        data-notebook-download="barnards_star_prv.ipynb"
        download="barnards_star_prv.ipynb">Download as notebook</a>
   </p>

The star is retrieved dynamically as
``{'teff': 3200, 'logg': 5.0, 'metallicity': -0.5, 'alpha': 0.0}``.
Each exposure is a ramp from
:func:`~hispecdrp.simulations.simulate_ramp.simulate_ramp` with the Zemax
wavelengths and the detector maps of the :doc:`/simulations/calibrations/zemax_calibrations`. Fiber 1
holds the star, fiber 2 an etalon, and fiber 3 the sky. The sky is also added
to the science fiber. The notebook sets the barycentric velocity to 0.

Stage 0, 1 and 2 are run with
:func:`~hispecdrp.simulations.e2e.run_e2e_sim_stellar_rv`. The line mask is
made from the same PHOENIX model with
:func:`~hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template`.
Stage 2 measures the stellar RV of fiber 1.

The notebook first reduces one exposure at the systemic velocity, then a short
sequence of exposures whose injected velocity follows a 15 m/s planet.

Replace ``/path/to/test_data/barnards_star_prv`` with an absolute directory
outside this repository.

.. code-block:: python

   import os
   from pathlib import Path

   OUT = Path("/path/to/test_data/barnards_star_prv")
   OUT.mkdir(parents=True, exist_ok=True)
   os.environ.setdefault("HISPECDRP_CACHE", str(OUT / "cache"))
   os.environ.setdefault("KOA_CALIBRATION_CACHE", str(OUT / "koa_calibration_cache"))
   os.environ["HISPECDRP_KOA_CONNECT_REMOTE"] = "false"
   print("OUT", OUT)
   print("HISPECDRP_CACHE", os.environ["HISPECDRP_CACHE"])

.. code-block:: python

   import numpy as np

   from hispecdrp import datamodels
   from hispecdrp.primitives.utils.ccf.line_masks import make_line_mask_from_template
   from hispecdrp.simulations.e2e import run_e2e_sim_stellar_rv
   from hispecdrp.simulations.simulate_cals import get_zemax_sim_cal_paths
   from hispecdrp.simulations.simulate_ramp import simulate_ramp

   SPECTROGRAPH = "BSPEC"
   TEMPLATE = {"teff": 3200, "logg": 5.0, "metallicity": -0.5, "alpha": 0.0}
   MAG_AB = 6.15
   STELLAR_RV = -110.1e3  # m/s
   cals = get_zemax_sim_cal_paths(SPECTROGRAPH)
   mask = make_line_mask_from_template(
       TEMPLATE, min_prominence=0.01, max_match_distance=200.0
   )
   gain = datamodels.open(cals["gain"])
   detflat = datamodels.open(cals["detflat"])
   bias = datamodels.open(cals["bias"])
   dark = datamodels.open(cals["dark"])
   rn = datamodels.open(cals["rn"])

   def simulate_barnard(vel_m_s, seed, mjd_start=None):
       meta = {
           "target_name": "Barnard Star",
           "target_ra": 269.4520417,
           "target_dec": 4.6933639,
           "target_barycentric_velocity": 0.0,
       }
       if mjd_start is not None:
           meta["mjd_start"] = mjd_start
       ramp, _ = simulate_ramp(
           spectrograph=SPECTROGRAPH,
           template=TEMPLATE,
           mag_ab=MAG_AB,
           filter_band="J",
           vel_target=vel_m_s,
           n_reads=10,
           wavesol=None,
           fibers={1: "science", 2: "etalon", 3: "sky"},
           include_sky=True,
           gain=gain.gain,
           flat=detflat.flat,
           bias=bias.bias,
           ktc_noise=bias.ktc,
           dark=dark.rate,
           read_noise=rn.rn,
           seed=seed,
           meta=meta,
       )
       return ramp

   def reduce_ramp(ramp, vel_m_s):
       return run_e2e_sim_stellar_rv(
           ramp,
           stage2_params={
               "stellar_rv": {
                   "mask": mask,
                   "mask_interp": "spline",
                   "mask_min_prominence": 0.04,
                   "mask_min_depth": 0.02,
                   "mask_max_asymmetry": 0.2,
                   "mask_max_line_width": 5.0,
                   "mask_max_tilt": 0.5,
                   "mask_min_line_sep": 0.0,
                   "chunk_mode": "order",
                   "ccf_input_velocity": vel_m_s,
                   "vel_half_window": 8.0,
                   "vel_step": 50.0,
                   "do_fibers": ["1"],
               }
           },
           output_dir=str(OUT),
           save_result=False,
       )

One exposure at the systemic velocity
-------------------------------------

.. code-block:: python

   ramp = simulate_barnard(STELLAR_RV, seed=0)
   products = reduce_ramp(ramp, STELLAR_RV)
   print("injected", STELLAR_RV, "recovered", products["L2"].rvccfavg_fib1["RV"][0])

Short PRV sequence with a 15 m/s planet
---------------------------------------

.. code-block:: python

   nights = 3
   exposures_per_night = 3
   period = 1.75
   semiamplitude = 15.0
   mjd0 = 61293.91667
   times = []
   for night in range(nights):
       for exposure in range(exposures_per_night):
           times.append(mjd0 + night + exposure * 0.01)
   times = np.asarray(times)
   phase = (times - times[0]) / period
   injected = STELLAR_RV + semiamplitude * np.sin(2 * np.pi * phase)

   recovered = []
   for i, (mjd, vel) in enumerate(zip(times, injected)):
       ramp = simulate_barnard(vel, seed=i, mjd_start=mjd)
       products = reduce_ramp(ramp, vel)
       rv = float(products["L2"].rvccfavg_fib1["RV"][0])
       recovered.append(rv)
       print(f"{mjd:.5f}  inj={vel:.2f}  rec={rv:.2f}  d={rv-vel:.2f} m/s")

   import matplotlib.pyplot as plt
   recovered = np.asarray(recovered)
   fig, ax = plt.subplots(figsize=(7.5, 4.2))
   ax.plot(times, injected, "o-", label="injected")
   ax.plot(times, recovered, "s--", label="recovered")
   ax.set_xlabel("MJD")
   ax.set_ylabel("RV (m/s)")
   ax.legend()
   fig.tight_layout()
   fig.savefig(OUT / "barnards_star_prv.png", dpi=150)

.. figure:: ../../_static/images/simulations/barnards_star_prv.png
   :alt: Injected and recovered Barnard star RVs for a 15 m/s planet
   :width: 100%

   Expected injected and recovered RVs from the short PRV sequence above.
