Instrument Model
================

All three simulators describe HISPEC with the same instrument model. This page lists what that
model is made of and where each part comes from.

Spectrographs, fibers and detector
----------------------------------

HISPEC has two spectrographs: BSPEC covers yJ in orders 110 to 148, and RSPEC covers HK in orders
60 to 97. Each has three fibers, numbered 1 to 3, and each fiber can hold any of the sources
described in :doc:`fiber_sources`. A simulated L0 or ramp is a full-detector frame of 4096 rows by
4160 columns, which includes the 64-column reference channel on the right.

Zemax HDF models
----------------

The geometry of the spectrographs comes from one Zemax model per spectrograph, stored as an HDF
file: ``HISPEC_yJ_20231006A-1_all_traces.hdf`` for BSPEC and ``HISPEC_HK_20231006B-1_all_traces.hdf``
for RSPEC. :func:`~hispecdrp.simulations.simulate_rate_map.get_zemax_hdf_data` downloads them from
Google Drive into the ``zemax/`` folder of the HISPEC DRP cache the first time they are needed. The
cache is the folder set by the ``HISPECDRP_CACHE`` environment variable, or ``hispecdrp/`` in the
astropy cache when it is unset.

For each fiber and order, the model holds samples of the trace position and wavelength along the
order, and PSFs at a set of wavelengths. The simulations use it as follows:

* **Traces.** The row of each order's trace at each detector column is a degree-6 polynomial of
  row vs. column fitted to the HDF trace samples
  (``get_zemax_trace_positions`` in ``hispecdrp.simulations.simulate_rate_map``).
* **Wavelengths.** The wavelength at each column is a degree-6 polynomial of wavelength vs. column
  fitted to the same samples
  (``get_zemax_wavelength_solution`` in the same module). These are the
  wavelengths the ``zemax_wavesol`` calibration holds (see :doc:`zemax_calibrations`). The
  simulators can instead place the light with another wavelength solution through their
  ``wavesol`` parameter, but the trace rows always come from the Zemax model.
* **PSFs.** :meth:`~hispecdrp.simulations.simulate_rate_map.SimulateRateMap.create_native_rate_map`
  renders the L0 and ramp simulations. It crops each Zemax PSF to an odd size, sums it over a
  detector pixel to make an effective PSF, and interpolates the effective PSFs linearly in
  wavelength along each order. A few PSFs of RSPEC orders 62 to 72 are left out. A
  continuous spectrum is resampled with a cubic spline onto 4 samples per pixel along the trace
  before it is rendered.
* **Blaze.** The blaze of each order is a sinc² function of the blaze angle and groove spacing in
  the HDF model, with the angle of incidence equal to the blaze angle
  (:func:`~hispecdrp.simulations.throughput.blaze_efficiency_sinc`). It is applied to every source,
  and ``blaze=False`` turns it off.

:func:`~hispecdrp.simulations.simulate_level1.simulate_L1` does not render a detector, so it uses
the Zemax model only for the blaze and, with ``lsf='zemax_epsf'``, for the 1D effective LSF made
from the Zemax PSFs. Its other LSF choices are described in :doc:`simulate_L1`.

Throughput and collecting area
------------------------------

The star and the sky are multiplied by the end-to-end telescope and instrument throughput without
the blaze (:func:`~hispecdrp.simulations.throughput.get_total_throughput`). It is read from the
files ``transmission_total_BSPEC_endTOend_NGS_woBlaze.txt`` (used below 1.4 µm) and
``transmission_total_RSPEC_endTOend_NGS_woBlaze.txt`` (used above), which are downloaded into the
resource cache, and is multiplied by a quantum efficiency of 0.9. The simulators always use the
natural guide star (NGS) curves. ``throughput=False`` turns the throughput off. The calibration
sources (etalon, LFC and HCL) are never multiplied by it.

The flux densities of the star, the sky and the etalon are converted to photon rates with the
area of a circle of the Keck primary diameter, 9.96 m.

Sky and tellurics
-----------------

The sky is the emission spectrum ``mk_skybg_zm_1.0_1.0_ph.dat``, resampled to a resolving power of
300,000 by :func:`~hispecdrp.utils.sky.get_sky_spectrum`.

Telluric absorption is only available in
:func:`~hispecdrp.simulations.simulate_level1.simulate_L1`, which multiplies the star (not the
sky) by the transmission at the mean of ``meta['airmass_start']`` and ``meta['airmass_end']``. The
L0 and ramp simulators raise an error when ``tellurics=True``.

Noise
-----

:func:`~hispecdrp.simulations.simulate_level0.simulate_L0` and
:func:`~hispecdrp.simulations.simulate_level1.simulate_L1` add only Poisson noise, and only when
``max_snr`` is given. :func:`~hispecdrp.simulations.simulate_ramp.simulate_ramp` adds the detector
noise as well: kTC noise, dark current, read noise and Poisson noise (see :doc:`simulate_ramp`).
