RV Recovery
===========

The RV recovery test injects a known stellar velocity into a simulated BSPEC
spectrum and measures it again with the Stage 2 line-mask CCF. The star is a
PHOENIX model retrieved from its parameters with
:func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_template`. The line mask
is made from that same model with
:func:`~hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template`.

.. raw:: html

   <p class="download-notebook">
     <a class="download-notebook-btn"
        href="../../_static/notebooks/rv_recovery.ipynb"
        data-notebook-download="rv_recovery.ipynb"
        download="rv_recovery.ipynb">Download as notebook</a>
   </p>

Setup
-----

The default star is a 3000 K, log g 4.5, solar-metallicity PHOENIX model at
J = 8 Vega. The injected velocities run from -25 km/s to +25 km/s in steps of
1 km/s. The spectrum is noiseless unless ``MAX_SNR`` is set.

The mask is made with ``min_prominence=0.01`` and ``max_match_distance=200`` m/s.
The CCF then keeps lines with prominence at least 0.04, depth at least 0.02,
asymmetry at most 0.2, width at most 5 km/s and tilt at most 0.5. It uses
``chunk_mode='order'``, spline interpolation, an 8 km/s half window and a
50 m/s step.

Replace ``/path/to/test_data/rv_recovery`` with an absolute directory outside
this repository.

.. code-block:: python

   import os
   from pathlib import Path

   OUT = Path("/path/to/test_data/rv_recovery")
   OUT.mkdir(parents=True, exist_ok=True)
   os.environ.setdefault("HISPECDRP_CACHE", str(OUT / "cache"))
   os.environ.setdefault("KOA_CALIBRATION_CACHE", str(OUT / "koa_calibration_cache"))
   os.environ["HISPECDRP_KOA_CONNECT_REMOTE"] = "false"
   print("OUT", OUT)
   print("HISPECDRP_CACHE", os.environ["HISPECDRP_CACHE"])

.. code-block:: python

   import numpy as np
   import scipy.constants

   from hispecdrp.driver.logging import quiet_pipeline_logging
   from hispecdrp.primitives.utils.ccf.line_masks import (
       get_line_mask_path,
       make_line_mask_from_template,
       plot_line_quantities,
   )
   from hispecdrp.primitives.wavesol.set_wavesol_primitive import SetInitialWLSPrimitive
   from hispecdrp.simulations.e2e import run_e2e_sim_stellar_rv
   from hispecdrp.simulations.plotting.rv_recovery import plot_line_bias, plot_rv_residuals
   from hispecdrp.simulations.simulate_cals import get_zemax_sim_cal_paths
   from hispecdrp.simulations.simulate_level0 import simulate_L0
   from hispecdrp.simulations.simulate_level1 import simulate_L1

   SPECTROGRAPH = "BSPEC"
   TEMPLATE = {"teff": 3000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}
   MAG_VEGA = 8.0
   FILTER_BAND = "J"
   VEL_STAR = np.arange(-25.0e3, 25.0e3 + 1, 1000.0)
   MAX_SNR = None
   SEED = 1

   MIN_PROMINENCE_INIT = 0.01
   MAX_MATCH_DISTANCE = 200.0
   MIN_PROMINENCE = 0.04
   MIN_DEPTH = 0.02
   MAX_ASYMMETRY = 0.2
   MAX_LINE_WIDTH = 5.0
   MAX_TILT = 0.5
   MIN_LINE_SEP = 0.0
   CCF_METHOD = "spline"
   CHUNK_MODE = "order"
   CCF_HALF_WIDTH = 8.0
   CCF_VEL_STEP = 50.0

.. code-block:: python

   make_line_mask_from_template(
       TEMPLATE,
       min_prominence=MIN_PROMINENCE_INIT,
       max_match_distance=MAX_MATCH_DISTANCE,
   )
   cals = get_zemax_sim_cal_paths(SPECTROGRAPH)
   mask_path = get_line_mask_path(TEMPLATE)
   plot_line_quantities(
       mask_path,
       MIN_PROMINENCE,
       MIN_DEPTH,
       MAX_ASYMMETRY,
       MAX_LINE_WIDTH,
       MAX_TILT,
       OUT / "rv_recovery_line_quantities.png",
       title=mask_path.name,
       min_line_sep=MIN_LINE_SEP,
   )
   print(mask_path)

.. figure:: ../../_static/images/simulations/rv_recovery_line_quantities.png
   :alt: Line quantities for the PHOENIX mask used in the RV recovery test
   :width: 100%

   Expected line-quantity plot from the mask used by the example above.

L0 path
-------

The star is rendered with the Zemax wavelengths and PSFs by
:func:`~hispecdrp.simulations.simulate_level0.simulate_L0` with ``wavesol=None``
and ``include_throughput=False``. Stage 1 extracts it and sets the
``lfc_wavesol_L0``. Stage 2 blaze-corrects it with the Zemax fiberflat and
measures the RV.

L1 path
-------

The star is placed with the ``zemax_wavesol`` and convolved with the Zemax
effective LSF by :func:`~hispecdrp.simulations.simulate_level1.simulate_L1`,
without the blaze or the throughput.
:class:`~hispecdrp.primitives.wavesol.set_wavesol_primitive.SetInitialWLSPrimitive`
gives it the ``lfc_wavesol_L1``. Stage 2 blaze-corrects it with the
``pixel_width_fiberflat`` and measures the RV.

The two LFC wavelength solutions differ by a few m/s along each order, so the
L0 and L1 paths are each consistent with themselves. See
:doc:`/simulations/calibrations/zemax_calibrations`.

.. code-block:: python

   def stage2_params(vel_star, suffix):
       return {
           "sky_sub": {"run": False},
           "stellar_rv": {
               "method": "line_mask",
               "mask": str(mask_path),
               "mask_interp": CCF_METHOD,
               "mask_line_width": 0.0,
               "mask_min_depth": MIN_DEPTH,
               "mask_max_asymmetry": MAX_ASYMMETRY,
               "mask_max_tilt": MAX_TILT,
               "mask_max_line_width": MAX_LINE_WIDTH,
               "mask_min_prominence": MIN_PROMINENCE,
               "mask_min_line_sep": MIN_LINE_SEP,
               "rvsys": 0.0,
               "chunk_mode": CHUNK_MODE,
               "ccf_input_velocity": vel_star,
               "vel_half_window": CCF_HALF_WIDTH,
               "vel_step": CCF_VEL_STEP,
               "do_fibers": ["1"],
               "save_result": False,
           },
       }


   def get_rvs(products, vel_star):
       result = products["L2"]
       lines = result.rvccf_fib1
       line_orders = np.asarray(lines["ORDER"], dtype=int)
       line_rest_waves = np.asarray(lines["WAVECENTER"], dtype=float) / (
           1 + vel_star / scipy.constants.c
       )
       line_rvs = np.asarray(lines["RV"], dtype=float)
       return {
           "rv": float(result.rvccfavg_fib1["RV"][0]),
           "rv_err": float(result.rvccfavg_fib1["RV_ERR"][0]),
           "lines": (line_orders, line_rest_waves, line_rvs),
       }


   def measure_rv_L0(vel_star):
       model = simulate_L0(
           SPECTROGRAPH,
           template=TEMPLATE,
           mag_vega=MAG_VEGA,
           filter_band=FILTER_BAND,
           vel_target=vel_star,
           max_snr=MAX_SNR,
           wavesol=None,
           include_throughput=False,
           seed=SEED,
       )
       with quiet_pipeline_logging():
           products = run_e2e_sim_stellar_rv(
               model,
               stage1_params={"set_wavesol": {"wavesol": cals["lfc_wavesol_L0"]}},
               stage2_params=stage2_params(vel_star, "L0"),
               output_dir=str(OUT),
               save_result=False,
           )
       return get_rvs(products, vel_star)


   def measure_rv_L1(vel_star):
       model, _ = simulate_L1(
           SPECTROGRAPH,
           template=TEMPLATE,
           mag_vega=MAG_VEGA,
           filter_band=FILTER_BAND,
           vel_target=vel_star,
           max_snr=MAX_SNR,
           wavesol=cals["zemax_wavesol"],
           include_blaze=False,
           include_throughput=False,
           seed=SEED,
       )
       with quiet_pipeline_logging():
           model = SetInitialWLSPrimitive.call(
               model, wavesol=cals["lfc_wavesol_L1"], save_result=False
           )
       params = stage2_params(vel_star, "L1")
       params["blaze_corr"] = {
           "fiberflat": cals["pixel_width_fiberflat"],
           "remove_lamp_spectrum": False,
           "run": True,
       }
       with quiet_pipeline_logging():
           products = run_e2e_sim_stellar_rv(
               model,
               stage2_params=params,
               output_dir=str(OUT),
               save_result=False,
           )
       return get_rvs(products, vel_star)

What the test writes
--------------------

For each path the test writes the recovered-minus-injected residuals, the bias
of each order chunk, the CCFs of the chunks whose bias scatters most, and the
per-line residuals against wavelength.

The full test uses every velocity in ``VEL_STAR``. Set ``VEL_RUN`` to a subset
for a shorter run.

.. code-block:: python

   VEL_RUN = VEL_STAR  # or VEL_STAR[::5] for a shorter run

   def run_path(measure, prefix):
       results = [measure(v) for v in VEL_RUN]
       rv = np.array([r["rv"] for r in results])
       rv_err = np.array([r["rv_err"] for r in results])
       lines = [r["lines"] for r in results]
       residual = rv - VEL_RUN
       print(
           f"{prefix}: std={np.std(residual)*100:.2f} cm/s  "
           f"mean={np.mean(residual)*100:.2f} cm/s  "
           f"ptp={np.ptp(residual)*100:.2f} cm/s"
       )
       plot_rv_residuals(VEL_RUN, rv, rv_err, prefix, OUT / f"{prefix}_residuals.png")
       plot_line_bias(VEL_RUN, lines, CHUNK_MODE, prefix, OUT / f"{prefix}_line_bias.png")
       return rv

   rv_L1 = run_path(measure_rv_L1, "rv_recovery_L1")
   rv_L0 = run_path(measure_rv_L0, "rv_recovery_L0")

.. figure:: ../../_static/images/simulations/rv_recovery_L1_residuals.png
   :alt: Recovered minus injected RV for the L1 path
   :width: 100%

   Expected L1 residual plot from the example above.

.. figure:: ../../_static/images/simulations/rv_recovery_L1_line_bias.png
   :alt: Per-chunk line bias for the L1 path
   :width: 100%

   Expected L1 line-bias plot from the example above.

.. figure:: ../../_static/images/simulations/rv_recovery_L0_residuals.png
   :alt: Recovered minus injected RV for the L0 path
   :width: 100%

   Expected L0 residual plot from the example above.

.. figure:: ../../_static/images/simulations/rv_recovery_L0_line_bias.png
   :alt: Per-chunk line bias for the L0 path
   :width: 100%

   Expected L0 line-bias plot from the example above.
