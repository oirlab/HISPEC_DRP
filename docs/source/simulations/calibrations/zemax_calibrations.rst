Zemax Calibrations
==================

A simulated exposure should only be reduced with calibrations that match how it was made. The
**Zemax calibrations** are a set of simulated calibrations rendered with information from the Zemax optical model of HISPEC.

Retrieving Zemax Calibrations
-----------------------------

:func:`~hispecdrp.simulations.simulate_cals.get_zemax_sim_cal_paths` returns the file path of
each calibration, keyed by name:

.. raw:: html

   <p class="download-notebook">
     <a class="download-notebook-btn"
        href="../../_static/notebooks/zemax_calibrations.ipynb"
        data-notebook-download="zemax_calibrations.ipynb"
        download="zemax_calibrations.ipynb">Download as notebook</a>
   </p>

Replace ``/path/to/test_data/zemax_calibrations`` with an absolute directory outside this repository.

.. code-block:: python

   import os
   from pathlib import Path

   OUT = Path("/path/to/test_data/zemax_calibrations")
   OUT.mkdir(parents=True, exist_ok=True)
   os.environ.setdefault("HISPECDRP_CACHE", str(OUT / "cache"))
   os.environ.setdefault("KOA_CALIBRATION_CACHE", str(OUT / "koa_calibration_cache"))
   os.environ["HISPECDRP_KOA_CONNECT_REMOTE"] = "false"
   print("OUT", OUT)
   print("HISPECDRP_CACHE", os.environ["HISPECDRP_CACHE"])

.. code-block:: python

   from hispecdrp.simulations.simulate_cals import get_zemax_sim_cal_paths

   cals = get_zemax_sim_cal_paths("BSPEC")
   print(cals["zemax_wavesol"])

The first call builds them with :func:`~hispecdrp.simulations.simulate_cals.get_zemax_sim_cals`
and saves them as ``<name>.fits`` in ``$HISPECDRP_CACHE/test_calibrations/<spectrograph>/``. Later calls reuse the files, unless one is missing or ``remake=True`` is
given. Nothing is registered in a calibration DB.

List of Zemax Calibrations
--------------------------

All Zemax calibrations are generated from noiseless simulations, and each is made from one frame,
except the trace and fiberflat calibrations, which need one frame per fiber. Nothing is coadded.

Detector Calibrations
+++++++++++++++++++++

These are made directly, without a pipeline, by
:func:`~hispecdrp.simulations.simulate_cals.make_stage0_cals`. Each is a constant map over the
full detector.

- **dq** (:class:`~hispecdrp.datamodels.dq.DQModel`): The data quality map. It flags the 4
  reference pixels on every edge of the detector and the 64-column reference channel. The other
  detector calibrations carry the same DQ map.

- **saturation** (:class:`~hispecdrp.datamodels.saturation.SaturationModel`): A saturation
  threshold of 65535 DN, the largest uint16 value.

- **nonlin** (:class:`~hispecdrp.datamodels.nonlin.NonlinearCorrectionModel`): The nonlinearity
  correction, a straight line, so it changes nothing. Its threshold and maximum are 90% of
  65535 DN.

- **gain** (:class:`~hispecdrp.datamodels.gain.GainModel`): 1.1 e-/DN.

- **bias** (:class:`~hispecdrp.datamodels.bias.BiasModel`): 1000 e-, with a kTC noise of 50 e-.

- **rn** (:class:`~hispecdrp.datamodels.read_noise.ReadNoiseModel`): A read noise of 5 e-.

- **dark** (:class:`~hispecdrp.datamodels.dark.DarkModel`): Zero dark current.

- **detflat** (:class:`~hispecdrp.datamodels.detector_flat.DetectorFlatModel`): A detector flat
  of 1.

Trace Calibrations
++++++++++++++++++

These come from one 1000 K white-light frame per fiber, rendered with the Zemax wavelengths by
:func:`~hispecdrp.simulations.simulate_cals.make_fiberflat_L0`.
:func:`~hispecdrp.simulations.simulate_cals.make_fiberflat_cals` runs the frames through
:class:`~hispecdrp.pipelines.calibration.process_fiberflats_pipeline.ProcessFiberflatsPipeline`
with the ``zemax_wavesol``.

- **tracepos** (:class:`~hispecdrp.datamodels.tracepos.TracePosModel`): The trace position of
  every fiber and order.

- **traceprof** (:class:`~hispecdrp.datamodels.traceprof.TraceProfModel`): The trace profile
  (extraction weights) of every fiber and order.

Spectrum Calibrations
+++++++++++++++++++++

- **zemax_wavesol** (:class:`~hispecdrp.datamodels.sim_wavesol.SimulatedWavesolModel`): The
  Zemax model's wavelength at every column of every order and fiber, made directly, without a
  pipeline, by :func:`~hispecdrp.simulations.simulate_cals.make_zemax_wavesol`. In each fiber it
  is one 2D Chebyshev polynomial fitted to the Zemax trace samples of every order, the same wavelengths the simulators place the light with.

- **fiberflat** (:class:`~hispecdrp.datamodels.fiberflat.FiberflatModel`): The fiberflat
  spectrum of every fiber and order. It comes from the same white-light frames and the same run
  of :class:`~hispecdrp.pipelines.calibration.process_fiberflats_pipeline.ProcessFiberflatsPipeline`
  as the trace calibrations
  (:func:`~hispecdrp.simulations.simulate_cals.make_fiberflat_L0` and
  :func:`~hispecdrp.simulations.simulate_cals.make_fiberflat_cals`).

- **lfc_wavesol_L0** (:class:`~hispecdrp.datamodels.lfcwavesol.LFCWavesolModel`): The LFC
  wavelength solution. It comes from one LFC frame in all three fibers, rendered with the Zemax
  wavelengths by :func:`~hispecdrp.simulations.simulate_cals.make_lfc_L0`.
  :func:`~hispecdrp.simulations.simulate_cals.make_lfc_cals` extracts the frame with
  :class:`~hispecdrp.pipelines.stage1.stage1_pipeline.Stage1Pipeline`, with the trace
  calibrations and the ``zemax_wavesol`` as its initial wavelength solution. It then runs it
  through :class:`~hispecdrp.pipelines.calibration.process_lfc_pipeline.ProcessLFCPipeline`,
  which blaze corrects it with the fiberflat, fits the LFC lines and fits the wavelength solution.

- **lsf** (:class:`~hispecdrp.datamodels.gausslsf.GaussianLSFModel`): The Gaussian LSF of every
  fiber and order, fitted to the LFC lines in the same run of
  :class:`~hispecdrp.pipelines.calibration.process_lfc_pipeline.ProcessLFCPipeline` as the
  ``lfc_wavesol_L0`` (:func:`~hispecdrp.simulations.simulate_cals.make_lfc_L0` and
  :func:`~hispecdrp.simulations.simulate_cals.make_lfc_cals`).

The ``lfc_wavesol_L0`` and ``fiberflat`` go with stars simulated as L0s. Stars simulated as L1s
without the blaze and the throughput have their own two:

- **pixel_width_fiberflat** (:class:`~hispecdrp.datamodels.fiberflat.FiberflatModel`): A
  fiberflat whose spectrum is the width in microns of each pixel of the ``zemax_wavesol``, with
  zero errors and no DQ flags (:func:`~hispecdrp.simulations.simulate_cals.make_pixel_width_fiberflat`). Blaze
  correction with it turns such an L1, in e-/s per pixel, into e-/s per micron.

- **lfc_wavesol_L1** (:class:`~hispecdrp.datamodels.lfcwavesol.LFCWavesolModel`): The LFC
  wavelength solution of a noiseless LFC L1 in all three fibers, simulated by
  :func:`~hispecdrp.simulations.simulate_level1.simulate_L1` with the ``zemax_wavesol``, the Zemax
  effective LSF and no blaze or throughput, and fitted by
  :class:`~hispecdrp.pipelines.calibration.process_lfc_pipeline.ProcessLFCPipeline` with blaze
  correction by the ``pixel_width_fiberflat``
  (:func:`~hispecdrp.simulations.simulate_cals.make_lfc_wavesol_L1`).



Matching a simulation to them
-----------------------------

The Zemax calibrations match a simulation that places the light with the Zemax wavelengths:

* :func:`~hispecdrp.simulations.simulate_level0.simulate_L0` and
  :func:`~hispecdrp.simulations.simulate_ramp.simulate_ramp` with ``wavesol=None``;
* :func:`~hispecdrp.simulations.simulate_level1.simulate_L1` with
  ``wavesol=cals['zemax_wavesol']``.

The simulators' defaults do not use them. By default, ``wavesol='lfc'`` selects the
``lfc_wavesol`` from the local calibration DB (``KOA_CALIBRATION_CACHE``), ``simulate_L1`` selects
its LSF from it, and ``simulate_ramp`` selects its detector calibrations from it. Without such a
DB, pass the Zemax calibrations explicitly, as the examples on :doc:`/simulations/generating/simulate_ramp`,
:doc:`/simulations/generating/simulate_L0` and :doc:`/simulations/generating/simulate_L1` do.

Using Zemax Calibrations
------------------------

The simplest way to reduce a simulation with the Zemax calibrations is
:func:`~hispecdrp.simulations.e2e.run_e2e_sim_stellar_rv`. It takes a simulated ramp, L0 or L1
and runs the pipelines that apply to it: Stage 0, 1 and 2 for a ramp, Stage 1 and 2 for an L0,
and Stage 2 for an L1. It returns the products in a dict with the keys ``'L0'``, ``'L1'`` and
``'L2'``.

By default, every pipeline uses the Zemax calibrations:

- Stage 0 uses the detector calibrations.
- Stage 1 extracts with the ``tracepos`` and ``traceprof`` and sets the ``zemax_wavesol``.
- Stage 2 blaze corrects and sky subtracts with the ``fiberflat``. The ``fiberflat`` is an
  extracted 1000 K lamp, so the blaze correction divides the lamp spectrum out of it
  (``remove_lamp_spectrum``), or the star would be left divided by that blackbody.

To change a primitive's parameters, pass that pipeline's ``stage0_params``, ``stage1_params`` or
``stage2_params``. Each is a dict that maps a primitive to its parameters, given on top of the
defaults above. A calibration given there replaces only that default. With a fiberflat that holds
no lamp spectrum, such as the ``pixel_width_fiberflat``, also give
``'remove_lamp_spectrum': False``.

Measuring with an LFC wavelength solution
+++++++++++++++++++++++++++++++++++++++++

The defaults above give the star the ``zemax_wavesol``, the same wavelengths it was placed with.
To measure it instead with an LFC wavelength solution that went through the same steps as the
star, use the LFC solution and fiberflat of the level the star was simulated at. These examples
put the star alone in fiber 1, so sky subtraction is skipped with ``'sky_sub': {'run': False}``.

**Stars simulated as L0s.** Simulate the star with ``wavesol=None``. Stage 1 sets the
``lfc_wavesol_L0`` in place of the ``zemax_wavesol``:

.. code-block:: python

   model_L0 = simulate_L0('BSPEC', template=template, mag_vega=8.0, filter_band='J',
                          vel_target=vel_target, wavesol=None, include_throughput=False)
   products = run_e2e_sim_stellar_rv(
       model_L0,
       stage1_params={'set_wavesol': {'wavesol': cals['lfc_wavesol_L0']}},
       stage2_params={'sky_sub': {'run': False}, 'stellar_rv': {'mask': mask}},
       output_dir=str(OUT),
       save_result=False,
   )

**Stars simulated as L1s.** Simulate the star on the ``zemax_wavesol`` with
``include_blaze=False`` and ``include_throughput=False``, as the ``lfc_wavesol_L1`` was. Stage 2 blaze corrects with the
``pixel_width_fiberflat``, which turns e-/s per pixel into e-/s per micron. An L1 enters at
Stage 2, which has no ``set_wavesol`` step, so the star's wavelengths are replaced with those of
the ``lfc_wavesol_L1`` before it runs:

.. code-block:: python

   from hispecdrp import datamodels

   model_L1, _ = simulate_L1('BSPEC', template=template, mag_vega=8.0, filter_band='J',
                             vel_target=vel_target, wavesol=cals['zemax_wavesol'],
                             include_blaze=False, include_throughput=False)
   lfc_wavesol = datamodels.open(cals['lfc_wavesol_L1'])
   wave = model_L1.wave_fib1
   for i, order in enumerate(model_L1.make_order_vec()):
       wave[i] = lfc_wavesol.wave_fib1[lfc_wavesol.order_index(order)]
   model_L1.wave_fib1 = wave
   products = run_e2e_sim_stellar_rv(
       model_L1,
       stage2_params={
           'sky_sub': {'run': False},
           'stellar_rv': {'mask': mask},
           'blaze_corr': {
               'fiberflat': cals['pixel_width_fiberflat'],
               'remove_lamp_spectrum': False,
           },
       },
       output_dir=str(OUT),
       save_result=False,
   )

Each path is consistent only with itself: the two LFC solutions differ by a few m/s along each
order, so the L0 and L1 paths don't recover the same RVs.
