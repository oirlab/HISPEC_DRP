=====================
HISPEC Data Resources
=====================

This page lists the external data files that the HISPEC DRP uses. The DRP downloads them the first
time they are needed and keeps them in the HISPEC DRP cache, whose root is the ``HISPECDRP_CACHE``
environment variable, or ``<astropy cache>/hispecdrp`` when it is not set. A cached file is used
without an internet connection.

All files except stellar templates are stored on `Google Drive <https://drive.google.com/drive/folders/1BfMkCz-QCtIljGTGNKIGTF_lzAJcZabO?usp=drive_link>`_.

Their Drive file IDs are in ``GDRIVE_FILE_IDS``
(``hispecdrp/utils/resources.py``), keyed by file name.

:func:`~hispecdrp.utils.resources.get_resource_path` downloads them into the ``resources/`` folder of the cache. The Zemax files are the exception: :func:`~hispecdrp.simulations.simulate_rate_map.get_zemax_hdf_data` downloads them into the ``zemax/`` folder.

Zemax Files
-----------

Each spectrograph has one Zemax HDF model of its traces and PSFs. The files are read with :func:`~hispecdrp.simulations.simulate_rate_map.get_zemax_hdf_data`.

**BSPEC**: ``HISPEC_yJ_20231006A-1_all_traces.hdf``
**RSPEC**: ``HISPEC_HK_20231006B-1_all_traces.hdf``

Each file holds the trace samples of every fiber and order (``CCD_1/fiber_#/order#``) and the 2D PSF stamps of each order at a set of wavelengths (``psf_order_#``).

Stellar Models
--------------

The stellar templates are PHOENIX-ACES-AGSS-COND-2011 high-resolution models.
:func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_template` takes the grid point nearest to the
given Teff, logg, metallicity and alpha, downloads the model and its wavelength grid
(``WAVE_PHOENIX-ACES-AGSS-COND-2011.fits``) from the PHOENIX FTP server
(``phoenix.astro.physik.uni-goettingen.de``), and keeps them in the ``phoenix/`` folder of the cache.

Atmospheric Models
------------------

Two Mauna Kea atmosphere models come from Gemini Observatory
(https://www.gemini.edu/sciops/ObsProcess/obsConstraints/atm-models/). Users of them should cite
Lord (1992) and acknowledge Gemini Observatory.

* ``mktrans_zm_10_10.dat``: the zenith transmission (wavelength in microns). It is the default
  telluric model of the telluric correction.
* ``mk_skybg_zm_1.0_1.0_ph.dat``: the sky background (wavelength in nm, ph/s/m²/arcsec²/nm). The
  simulations read it with ``hispecdrp/utils/sky.py``, which converts the wavelengths to microns.

Throughput
----------

The end-to-end throughput models of the telescope and instrument, without the blaze, for NGS or LGS
adaptive optics. They are CSV files of wavelength (nm, 900-2600) and transmission, read by
``hispecdrp/simulations/throughput.py`` for the simulations only, which converts the wavelengths to
microns.

* ``transmission_total_BSPEC_endTOend_LGS_woBlaze.txt``
* ``transmission_total_BSPEC_endTOend_NGS_woBlaze.txt``
* ``transmission_total_RSPEC_endTOend_LGS_woBlaze.txt``
* ``transmission_total_RSPEC_endTOend_NGS_woBlaze.txt``

Calibration Sources
-------------------

* ``B0215.HISPEC.gascells.JPL-FTS.h5``: the JPL FTS transmission spectra of the HISPEC gas cells
  (session B0215, the "a" scan of each cell and the scan with no cell). They are read by
  ``read_gascell_fts`` in ``hispecdrp/primitives/wavesol/gascell_utils.py``.
* ``HCL_lines_nir.txt``: the uranium hollow cathode lamp line list (`Redman et al., ApJS <https://iopscience.iop.org/article/10.1088/0067-0049/195/2/24>`_), in CDS
  machine-readable format. It is read by the HCL line fitting primitive.

Photometry
----------

The 2MASS J, H and K relative spectral responses (`Cohen et al. 2003, AJ 126, 1090 <https://iopscience.iop.org/article/10.1086/376474>`_) are
``2MASS.J.dat``, ``2MASS.H.dat`` and ``2MASS.K.dat``, with wavelengths in Angstroms. They are read
by ``fetch_svo_2mass_filter`` in ``hispecdrp/utils/photometry.py``, which converts the wavelengths to
microns, and are used to scale templates to a 2MASS magnitude
(:func:`~hispecdrp.utils.photometry.scale_to_2mass_mag`).
