Simulating Up-the-ramp Data
===========================

:func:`~hispecdrp.simulations.simulate_level0.simulate_L0` simulates an L0: a rate map of the full
detector in e-/s per pixel, as Stage 0 would give it, without simulating the reads. The source of
each fiber is rendered onto the detector with the Zemax traces and PSFs, and Poisson noise is added
when ``max_snr`` is given.

Example
-------

This simulates a 4000 K star in fiber 1 with the sky added to it, the sky in fiber 2 and the
etalon in fiber 3, and then runs Stage 1 and 2 on it with the :doc:`/simulations/calibrations/zemax_calibrations`.

.. raw:: html

   <p class="download-notebook">
     <a class="download-notebook-btn"
        href="../../_static/notebooks/simulate_L0.ipynb"
        data-notebook-download="simulate_L0.ipynb"
        download="simulate_L0.ipynb">Download as notebook</a>
   </p>

Replace ``/path/to/test_data/simulate_L0`` with an absolute directory outside this repository.

.. code-block:: python

   import os
   from pathlib import Path

   OUT = Path("/path/to/test_data/simulate_L0")
   OUT.mkdir(parents=True, exist_ok=True)
   os.environ.setdefault("HISPECDRP_CACHE", str(OUT / "cache"))
   os.environ.setdefault("KOA_CALIBRATION_CACHE", str(OUT / "koa_calibration_cache"))
   os.environ["HISPECDRP_KOA_CONNECT_REMOTE"] = "false"
   print("OUT", OUT)
   print("HISPECDRP_CACHE", os.environ["HISPECDRP_CACHE"])

.. code-block:: python

   from hispecdrp.primitives.utils.ccf.line_masks import make_line_mask_from_template
   from hispecdrp.simulations.e2e import run_e2e_sim_stellar_rv
   from hispecdrp.simulations.simulate_level0 import simulate_L0

   template = {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}

   model_L0 = simulate_L0(
       spectrograph="BSPEC",
       template=template,
       mag_vega=8.0,
       filter_band="J",
       vel_target=1000.0,
       max_snr=300,
       wavesol=None,
       fibers={1: "science", 2: "sky", 3: "etalon"},
       include_sky=True,
       seed=0,
   )

   products = run_e2e_sim_stellar_rv(
       model_L0,
       stage2_params={"stellar_rv": {"mask": make_line_mask_from_template(template)}},
       output_dir=str(OUT),
       save_result=False,
   )
   print(products['L2'].rvccfavg_fib1)

``wavesol=None`` places the light with the Zemax model's own wavelengths, which the Zemax
calibrations match. :func:`~hispecdrp.simulations.e2e.run_e2e_sim_stellar_rv` returns the L1 and
L2.

Main parameters
---------------

``spectrograph``
   ``'BSPEC'`` or ``'RSPEC'``.

``template``, ``mag_ab`` or ``mag_vega``, ``filter_band``, ``vel_target``
   The science target, its 2MASS magnitude and its radial velocity in m/s. The template is a dict
   of PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) or a
   ``(wavelength, flux)`` tuple of astropy Quantities, with the flux a flux density.

``fibers``
   The source of each fiber: ``'science'``, ``'sky'``, ``'etalon'``, ``'lfc'`` or ``'hcl'``. The
   fibers left out are dark. The science target alone in fiber 1 by default.

   The etalon, LFC and HCL are scaled so their brightest pixel equals the brightest pixel of the
   science fibers, or without a science fiber, the brightest pixel of the brightest of them.

``max_snr`` or ``exposure_time``
   Give at most one. With ``max_snr``, the exposure time is chosen so the brightest pixel of the
   science fibers (of all fibers without a science fiber) has a Poisson SNR of ``max_snr``, and
   Poisson noise for that exposure time is added. The barycentric velocity is then computed at
   ``mjd_start``, since the exposure time is only known after the science target is rendered.
   Without it, the rate map is
   noiseless with zero errors, and
   ``exposure_time`` (0 by default) goes in the metadata and sets the time of the barycentric
   velocity. Read noise is never added; use :doc:`/simulations/generating/simulate_ramp` for detector noise.

``wavesol``
   The wavelength solution that places the light on the detector. None uses the Zemax model's own
   wavelengths. ``'lfc'`` (the default) and ``'zemax'`` select the ``lfc_wavesol`` or
   ``zemax_wavesol`` from the local calibration DB. A calibration model, path or cal ID is used as
   given.

``orders``
   The orders to simulate. The other orders are left dark. All orders by default.

``meta``
   Metadata of the exposure, such as ``mjd_start``, ``target_gaia_id`` or
   ``target_barycentric_velocity``.

``include_sky``
   Whether to add the sky to each science fiber. Off by default.

``include_tellurics``
   Whether to multiply the science target by the telluric transmission at the mean of
   ``meta['airmass_start']`` and ``meta['airmass_end']``, which must then be given. The sky is not
   multiplied by it. Off by default.

``include_blaze``, ``include_throughput``
   Whether to apply the blaze to every fiber and the throughput to the science and sky fibers.
   Both are on by default.

``seed``
   The seed of the random number generator for the noise.

To get the noiseless rate map as an array, without making an L0, use
:func:`~hispecdrp.simulations.simulate_level0.make_rate_map`.
