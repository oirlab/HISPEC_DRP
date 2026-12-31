Simulating 1D Spectra (L1 & L2)
===============================

:func:`~hispecdrp.simulations.simulate_level1.simulate_L1` simulates an L1 directly in 1D,
without a detector or spectral extraction. For each fiber, order and source, the spectrum is
multiplied by the throughput and the blaze, convolved with an LSF and sampled at the pixels of a
wavelength solution, which gives e-/s per pixel. The convolution with the LSF stands in for the
extraction.

Example
-------

This simulates a 4000 K star in fiber 1 with the sky added to it, and the sky in fiber 2, on the
``zemax_wavesol``
and with the LFC LSF of the :doc:`/simulations/calibrations/zemax_calibrations`, and then runs Stage 2 on it.

.. raw:: html

   <p class="download-notebook">
     <a class="download-notebook-btn"
        href="../../_static/notebooks/simulate_L1.ipynb"
        data-notebook-download="simulate_L1.ipynb"
        download="simulate_L1.ipynb">Download as notebook</a>
   </p>

Replace ``/path/to/test_data/simulate_L1`` with an absolute directory outside this repository.

.. code-block:: python

   import os
   from pathlib import Path

   OUT = Path("/path/to/test_data/simulate_L1")
   OUT.mkdir(parents=True, exist_ok=True)
   os.environ.setdefault("HISPECDRP_CACHE", str(OUT / "cache"))
   os.environ.setdefault("KOA_CALIBRATION_CACHE", str(OUT / "koa_calibration_cache"))
   os.environ["HISPECDRP_KOA_CONNECT_REMOTE"] = "false"
   print("OUT", OUT)
   print("HISPECDRP_CACHE", os.environ["HISPECDRP_CACHE"])

.. code-block:: python

   from hispecdrp.primitives.utils.ccf.line_masks import make_line_mask_from_template
   from hispecdrp.simulations.e2e import run_e2e_sim_stellar_rv
   from hispecdrp.simulations.simulate_cals import get_zemax_sim_cal_paths
   from hispecdrp.simulations.simulate_level1 import simulate_L1

   template = {"teff": 4000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}
   cals = get_zemax_sim_cal_paths("BSPEC")

   model_L1, sim_cals = simulate_L1(
       spectrograph="BSPEC",
       template=template,
       mag_vega=8.0,
       filter_band="J",
       vel_target=1000.0,
       max_snr=300,
       wavesol=cals["zemax_wavesol"],
       lsf=cals["lsf"],
       fibers={1: "science", 2: "sky"},
       include_sky=True,
       seed=0,
   )

   products = run_e2e_sim_stellar_rv(
       model_L1,
       stage2_params={"stellar_rv": {"mask": make_line_mask_from_template(template)}},
       output_dir=str(OUT),
       save_result=False,
   )
   print(products['L2'].rvccfavg_fib1)

:func:`~hispecdrp.simulations.e2e.run_e2e_sim_stellar_rv` runs only Stage 2 on an L1, with the
Zemax fiberflat for blaze correction by default. To simulate without the blaze and measure with
the LFC wavelength solution of an L1 LFC, see "Measuring with an LFC wavelength solution" in
:doc:`/simulations/calibrations/zemax_calibrations`.

Main parameters
---------------

The science target, the fibers, ``vel_target``, ``max_snr`` or ``exposure_time``, ``orders``,
``meta``, ``include_sky``, ``include_tellurics``, ``include_blaze``, ``include_throughput`` and
``seed`` work as in :doc:`/simulations/generating/simulate_L0`. Like ``simulate_L0``, it adds only Poisson noise. The L1 always has a row for every order; the orders that are not simulated are
NaN and flagged DO_NOT_USE. The parameters specific to L1 are:

``wavesol``
   The wavelength solution whose pixels the spectrum is sampled at. ``'lfc'`` (the default) and
   ``'zemax'`` select the ``lfc_wavesol`` or ``zemax_wavesol`` from the local calibration DB. A
   calibration model, path or cal ID is used as given. Unlike ``simulate_L0``, None is not allowed.

``lsf``
   The LSF the spectrum is convolved with:

   * ``'zemax'`` (the default) uses the Zemax effective PSFs, summed over their rows and interpolated in
     wavelength. The spectrum is put on a grid with one sample per Zemax PSF sample, aligned with
     the pixel centres, and each sample's light is spread over the pixels with its LSF;
   * ``'zemax_elsf'`` uses the same LSFs from
     :func:`~hispecdrp.simulations.lsf.make_zemax_elsf`, but convolves the spectrum on the same grid
     as the other LSFs and samples it at the pixel centres;
   * a ``GaussianLSFModel``, path or cal ID is used as given, such as the LFC LSF ``cals['lsf']``;
   * a number is a resolving power R and gives a Gaussian with FWHM = λ / R;
   * False skips the convolution.

``drift_etalon``
   The drift of the etalon in m/s, which Doppler shifts its lines.

``flux_density``
   Whether to divide each spectrum by its pixel width in microns, which gives e-/s/µm in place of
   e-/s per pixel.

Returned calibrations
---------------------

``simulate_L1`` returns the L1 and a dict of the calibrations it used: ``'wavesol'``, ``'lsf'``
(when the LSF is a calibration model) and ``'fiberflat'``. The fiberflat's spectrum is the blaze
applied to each fiber, times the throughput in a science or sky fiber.
