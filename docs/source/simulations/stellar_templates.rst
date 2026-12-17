Stellar Templates
=================

The star in a simulation comes from the ``template`` parameter, which is either a set of PHOENIX
parameters or your own spectrum.

PHOENIX models
--------------

A dict of PHOENIX parameters selects a PHOENIX-ACES-AGSS-COND-2011 high-resolution model:

.. code-block:: python

   template = {'teff': 4000, 'logg': 4.5, 'metallicity': 0.0, 'alpha': 0.0}

:func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_spectrum` takes the grid point nearest to
each parameter, downloads the model and its wavelength grid from the PHOENIX FTP server
(``phoenix.astro.physik.uni-goettingen.de``) the first time, and keeps them in the ``phoenix/``
folder of the HISPEC DRP cache. Parameters left out of the dict take the defaults
``teff=3000``, ``logg=4.5``, ``metallicity=0.0`` and ``alpha=0.0``.

Your own spectrum
-----------------

A tuple ``(wavelength, flux)`` of astropy Quantities is used as given. The flux must be a flux
density, in any unit that converts to erg/s/cm²/Å:

.. code-block:: python

   import astropy.units as u
   import numpy as np

   wave = np.linspace(0.8, 1.5, 10_000) * u.micron
   flux = np.ones(wave.size) * u.erg / u.s / u.cm**2 / u.AA
   template = (wave, flux)

Either way, the template is sorted by wavelength and kept only from 0.8 to 3 µm.

Brightness
----------

The template is scaled so its AB magnitude through a 2MASS filter equals the given magnitude
(:func:`~hispecdrp.utils.photometry.scale_to_2mass_mag`). Give the magnitude as ``mag_ab`` or
``mag_vega``, and its band as ``filter_band`` (``'J'``, ``'H'`` or ``'K'``). A Vega magnitude is
converted to AB with a fixed offset per band, and it is used when both are given. The 2MASS filter
curves are downloaded into the resource cache.

Doppler shift and barycentric velocity
--------------------------------------

The star is Doppler shifted by its radial velocity ``vel_star`` (m/s) and by the exposure's
barycentric velocity (BERV), with
:func:`~hispecdrp.primitives.utils.spectral_utils.doppler_shift_wave`. The BERV is:

* ``meta['target_barycentric_velocity']`` (m/s), if it is given;
* otherwise, for a target with a ``meta['target_gaia_id']``, the barycorrpy BERV computed from its
  Gaia coordinates, as the barycenter correction primitive computes it;
* otherwise 0.

The simulators write the BERV to ``meta.target_barycentric_velocity``, so Stage 2 uses the same
value. A Gaia ID makes the simulator query Gaia and 2MASS for the target's metadata.

Line masks for the RV
---------------------

To measure the RV of a simulated PHOENIX star with the stellar RV primitive, the intrinsic line
mask of the same model can be made with
:func:`~hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template`:

.. code-block:: python

   from hispecdrp.primitives.utils.ccf.line_masks import make_line_mask_from_template

   mask = make_line_mask_from_template(template)
