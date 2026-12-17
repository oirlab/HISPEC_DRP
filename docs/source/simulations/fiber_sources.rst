Fiber Sources
=============

Each simulator takes a ``fibers`` dict that says which sources go in which fiber. A fiber number
(1, 2 or 3) maps to one source or a list of sources:

.. code-block:: python

   fibers = {1: ['star', 'sky'], 2: 'sky', 3: 'etalon'}

This puts the star and the sky in fiber 1, the sky alone in fiber 2 and the etalon in fiber 3. The
fibers left out are dark in an L0 or a ramp, and are left out of an L1. With ``fibers=None``, the
star is put alone in fiber 1.

Sources
-------

``'star'``
   The stellar template, scaled to the given 2MASS magnitude, Doppler shifted and multiplied by
   the throughput (see :doc:`stellar_templates`). A ``template`` must be given when a fiber holds
   the star, and only then.

``'sky'``
   The sky emission spectrum, multiplied by the throughput (see :doc:`instrument_model`).

``'etalon'``
   The Airy transmission of the spectrograph's etalon, with a peak of 1 erg/s/cm²/Å
   (:func:`~hispecdrp.simulations.etalon.make_etalon_transmission`). The cavity length and finesse
   come from ``HISPECConfig.etalon_params``, which give a free spectral range of 30 GHz and a
   finesse of 30 for both spectrographs. In
   :func:`~hispecdrp.simulations.simulate_level1.simulate_L1`, ``drift_etalon`` (m/s) Doppler
   shifts the etalon lines.

``'lfc'``
   The laser frequency comb: unresolved lines at the modes of ``HISPECConfig.lfc_params``, at
   1 erg/s per mode.

``'hcl'``
   The uranium hollow cathode lamp: unresolved lines at the vacuum wavelengths of
   ``HCL_lines_nir.txt``, each with its relative photon flux in ph/s.

The LFC and HCL lines are the same ones
:func:`~hispecdrp.simulations.simulate_cals.make_lfc_L0` and
:func:`~hispecdrp.simulations.simulate_cals.make_hcl_L0` render for the calibration frames.

Brightness of the calibration sources
-------------------------------------

When a fiber holds the star, each etalon, LFC and HCL source is scaled so its brightest pixel
equals the brightest pixel of the fibers that hold the star (including the sky they hold). Without
a star, the calibration sources keep the rates above.

Fiber labels
------------

The simulators write an ``object_fiber`` label for every fiber in the metadata. A fiber that holds
the star is ``'SCIENCE'``. Any other fiber takes the label of its first source: ``'SKY'``,
``'ETALON-B'`` or ``'ETALON-R'``, ``'LFC-B'`` or ``'LFC-R'``, or ``'HCL'``. A dark fiber is
``'BLOCKED'``.
