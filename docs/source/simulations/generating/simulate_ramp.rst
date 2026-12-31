Simulating Ramps
================

:func:`~hispecdrp.simulations.simulate_ramp.simulate_ramp` simulates the up-the-ramp reads of an
exposure, so the L0 comes out of real ramp fitting in
:class:`~hispecdrp.pipelines.stage0.stage0_pipeline.Stage0Pipeline`. It renders the same
noiseless rate map as :doc:`/simulations/generating/simulate_L0`, then reads it out with the detector's gain, flat, bias,
kTC noise, dark current, read noise and Poisson noise.

Example
-------

This simulates a 4000 K star in fiber 1 with the sky added to it, and the sky in fiber 2, read out
with the
detector calibrations of the :doc:`/simulations/calibrations/zemax_calibrations`, and then runs Stage 0, 1 and 2 on it.

.. raw:: html

   <p class="download-notebook">
     <a class="download-notebook-btn"
        href="../../_static/notebooks/simulate_ramp.ipynb"
        data-notebook-download="simulate_ramp.ipynb"
        download="simulate_ramp.ipynb">Download as notebook</a>
   </p>

Replace ``/path/to/test_data/simulate_ramp`` with an absolute directory outside this repository.

.. code-block:: python

   import os
   from pathlib import Path

   OUT = Path("/path/to/test_data/simulate_ramp")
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
   from hispecdrp.simulations.simulate_ramp import simulate_ramp

   template = {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}

   cals = get_zemax_sim_cal_paths("BSPEC")
   gain = datamodels.open(cals["gain"])
   detflat = datamodels.open(cals["detflat"])
   bias = datamodels.open(cals["bias"])
   dark = datamodels.open(cals["dark"])
   rn = datamodels.open(cals["rn"])

   ramp, _ = simulate_ramp(
       spectrograph="BSPEC",
       template=template,
       mag_vega=8.0,
       filter_band="J",
       vel_target=1000.0,
       n_reads=10,
       wavesol=None,
       fibers={1: "science", 2: "sky"},
       include_sky=True,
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
       stage2_params={"stellar_rv": {"mask": make_line_mask_from_template(template)}},
       output_dir=str(OUT),
       save_result=False,
   )
   print(products["L2"].rvccfavg_fib1)

``wavesol=None`` places the light with the Zemax model's own wavelengths, which the Zemax
calibrations match. :func:`~hispecdrp.simulations.e2e.run_e2e_sim_stellar_rv` returns the L0, L1
and L2.

Main parameters
---------------

The science target, the fibers, ``vel_target``, ``orders``, ``meta``, ``wavesol``,
``include_sky``, ``include_tellurics``, ``include_blaze`` and ``include_throughput`` work as in
:doc:`/simulations/generating/simulate_L0`. The parameters specific to ramps are:

``n_reads`` or ``max_snr``
   Give exactly one. ``n_reads`` is the number of reads, at least 2. With ``max_snr``, the number
   of reads is the smallest that lets the brightest pixel of the science fibers (of all fibers
   without a science fiber) collect ``max_snr**2`` electrons, and the barycentric velocity is computed at
   ``mjd_start``. With ``n_reads``, it is computed at the middle of the ramp. The exposure time is
   ``(n_reads - 1) * readtime``.

``readtime``
   The time between reads in seconds, 1.7 by default.

``gain``, ``flat``, ``bias``, ``ktc_noise``, ``dark``, ``read_noise``
   Each is a detector map or one value for every pixel, in the units the calibrations store them
   in: e-/DN for the gain, DN for the bias, kTC noise and read noise, and DN/s for the dark. None,
   the default, selects the calibration from the local calibration DB. False turns the term off.

``nonlin_coeffs``
   The polynomial, highest order first, that maps the linear signal to the read signal in DN. None,
   the default, applies no nonlinearity, which matches the straight-line nonlinearity calibration
   of the Zemax calibrations.

``poisson_noise``
   Whether to add Poisson noise to the collected electrons and the dark current. True by default.

The reads are clipped and rounded to uint16, as on the detector. The function also returns the
detector calibrations it selected from the calibration DB, which is empty in the example above.

To read out a rate map you made yourself, use
:func:`~hispecdrp.simulations.simulate_ramp.make_ramp_from_rate_map`.
