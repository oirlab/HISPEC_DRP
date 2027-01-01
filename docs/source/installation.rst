Installation
============

Python Environment
------------------

It is highly recommended users create a new Python environment with either `venv <https://docs.python.org/3/library/venv.html>`_, `Anaconda <https://conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html>`_, or `uv <https://docs.astral.sh/uv/pip/environments/>`_. The pipeline supports Python versions 3.14 or newer.

To create a **uv** environment specifically for the latest stable release of ``hispecdrp`` (in this example, called **hispec**)::

    uv venv hispec --python 3.14

This will create a fresh Python 3.14 environment.

Once you have created your **uv** environment, activate it::

    source hispec/bin/activate


Install from GitHub
-------------------

1. Clone the repository:

.. code-block:: bash

    git clone https://github.com/oirlab/HISPEC_DRP

2. Install live version with pip:

.. code-block:: bash

   cd HISPEC_DRP
   pip install -e .

The ``-e`` (editable) flag uses the specified package directory as the "live" source code, and does not copy it to the usual site-packages directory.


Configure HISPECDRP Cache
-------------------------

The HISPEC DRP requires a cache directory to store a variety of data dependencies too large for the repository.

By default this is
``<astropy cache>/hispecdrp`` (usually ``~/.astropy/cache/hispecdrp``). To put it somewhere else,
set the **HISPECDRP_CACHE** environment variable:

.. code-block:: bash

   export HISPECDRP_CACHE=/path/to/hispecdrp_cache


Configure Calibration Cache
+++++++++++++++++++++++++++

The HISPEC DRP uses the `KOA Middleware <https://oirlab.github.io/KOA_Middleware/>`_ package to manage calibration files.
Calibrations are stored in ``calibrations/`` of the HISPEC DRP cache by default; set the **KOA_CALIBRATION_CACHE** environment variable to store them in another directory.

Required for Remote Database Access
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

See the `Calibration configuration <calibrations/configure.html>`_ documentation for instructions on setting up the calibration cache and authenticating with the remote database at Keck. This requires having a Keck Observer account and API token authenticated through the browser.

For most users, once authenticated, it is sufficient to:

1. Optionally set the **KOA_CALIBRATION_CACHE** environment variable to a local directory where calibration files will be stored. When it is unset, calibrations go to ``calibrations/`` in the HISPEC DRP cache (see ``HISPECDRP_CACHE`` below).

2. Install the package `python-dotenv <https://github.com/theskumar/python-dotenv>`_ to manage passwords through environment variables.

.. code-block:: bash

   uv pip install python-dotenv

3. Define a file called ``.env`` in the same directory as your project, with your Keck Observer login:

.. code-block:: text

   KECK_OBSERVER_EMAIL=you@example.com
   KECK_OBSERVER_PASSWORD=your_password

4. The DRP does not read ``.env`` itself. Load it at the start of your script or notebook:

.. code-block:: python

   from dotenv import load_dotenv

   load_dotenv()

See :doc:`Calibration Examples <quickstart/calibration_examples>`.

See the `Calibration database documentation <calibrations/calibration_database.html>`_ for more details on the calibration database.


Simulation Dependencies
-----------------------

It is possible to run simulations without any additional packages, but if you would like to run the pyechelle-based simulations,
please install the `pyechelle`_ package as well. Currently, HISPEC_DRP simulations depend
on a modified `fork`_ of pyechelle, which should be cloned and installed directly. This fork is not guaranteed to work as expected for other spectrographs. 
The ``available_models.txt`` in the ``pyechelle/models`` directory of pyechelle must contain the names of any .hdf files used for HISPEC simulations 
(included in the fork).

To install pyechelle from the fork, run:

.. code-block:: bash

   git clone https://gitlab.com/abgibbs/pyechelle.git
   cd pyechelle
   pip install -e .

.. _fork: https://gitlab.com/abgibbs/pyechelle
.. _pyechelle: https://gitlab.com/Stuermer/pyechelle


Run the unit tests (optional)
-----------------------------

First install the testing dependencies. Quotes are needed for some shells:

.. code-block:: bash

  pip install -e ".[test]"


Run the tests with:

.. code-block:: bash

  pytest -s


Environment Variables
---------------------

The following environment variables can be set to configure the DRP.


HISPEC DRP
++++++++++

- **HISPECDRP_CACHE** (Optional)
  Root directory of the HISPEC DRP cache. Default: ``<astropy cache>/hispecdrp`` (usually ``~/.astropy/cache/hispecdrp``). It holds ``calibrations/`` (the calibration cache unless ``KOA_CALIBRATION_CACHE`` is set), ``phoenix/`` (downloaded PHOENIX spectra unless ``PHOENIX_CACHE`` is set), ``line_masks/`` (the stellar line masks made from PHOENIX spectra), ``resources/`` (downloaded data files), ``zemax/`` (the downloaded Zemax model files) and ``test_calibrations/`` (the simulated Zemax calibrations).

- **PHOENIX_CACHE** (Optional)
  Directory of downloaded PHOENIX spectra. Default: ``phoenix/`` in the HISPEC DRP cache.

- **HISPECDRP_LOG_DIR** (Optional)
  Directory for HISPEC DRP log files. Default: the directory of the ``.py`` script that started Python, or the current working directory when there is no script (a notebook or an interactive session).

- **HISPECDRP_LOG_LEVEL** (Optional)
  Minimum level of the HISPEC DRP log records. Default: "INFO". Options are: "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL".

- **HISPECDRP_LOG_ENABLE_STDOUT** (Optional)
  Enable logging to standard output. Default: 'true'. Options are: 'true', 'false'.

- **HISPECDRP_LOG_ENABLE_FILE** (Optional)
  Enable logging to file. Default: 'false'. Options are: 'true', 'false'.

These logging variables override the package defaults, and a config file's ``logging`` block or a ``log_config`` passed to a primitive or pipeline overrides them (see :doc:`development/configuration`).


Calibrations
++++++++++++

- **KOA_CALIBRATION_CACHE** (Optional)
  Path to cached calibrations directory. Default: ``calibrations/`` in the HISPEC DRP cache (see ``HISPECDRP_CACHE``).

- **KECK_OBSERVER_EMAIL**, **KECK_OBSERVER_PASSWORD** (Required for remote database access)
  The email and password of your Keck Observer account.

- **HISPECDRP_KOA_CONNECT_REMOTE** (Optional)
  Whether calibration stores connect to the remote KOA database ('true' or 'false'). Default: 'true'.

- **HISPECDRP_CALIBRATION_VERSION** (Optional)
  Calibration version that calibration selectors look for when none is given.

- **HISPECDRP_MASTER_CAL** (Optional)
  Master-calibration filter that calibration selectors use when none is given.

- **HISPECDRP_SKIP_CALIBRATION_VERSION** (Optional)
  Set to 'true' to skip generating a calibration version when generating calibration filenames. Default: 'false'.

- **KOA_LOCAL_CALIBRATION_DATABASE_FILENAME** (Optional)
  Local SQLite database filename. Default: ``<instrument_name>_calibrations.db``. Full path is determined by this and the ``KOA_CALIBRATION_CACHE`` environment variable.

- **KOA_USE_CACHED_CALIBRATIONS** (Optional)
  Use cached files ('true' or 'false'). Default: 'true'.

- **KOA_CALDB_SYNC_INTERVAL** (Optional)
  Minimum number of seconds between automatic syncs of the local calibration database from the remote KOA database when a calibration store is opened. ``0`` syncs every time; a negative value disables automatic syncing. Default: ``3600``. Each successful sync is logged in the ``remote_syncs`` table of the local calibration database, so the interval is shared across processes.

- **KOA_LOCAL_CALIBRATION_DATABASE_TABLE_NAME** (Optional)
  Local database table name. Default: ``<instrument_name>``

- **KOA_CALIBRATIONS_URL** (Optional)
  Remote database URL. Default: Keck Observer API URL. Default is "https://www3.keck.hawaii.edu/api/calibrations", and will be replaced with the appropriate KOA URL in the future.

- **KOA_CALIBRATION_ORIGIN** (Optional)
  **BEHAVIOR SUBJECT TO CHANGE**
  Behavior for selecting calibrations for processing, and for registering new calibrations to the local database. Options are: "KECK", "LOCAL".


Catalog queries (Gaia / VizieR)
+++++++++++++++++++++++++++++++

Gaia DR3 lookups use the ESA Gaia Archive TAP service
(``astroquery.gaia``) by default. If TAP fails or returns no rows, the DRP falls
back to VizieR mirrors of Gaia DR3. 2MASS counterparts prefer the TAP
``tmass_psc_xsc`` cross-match joined to ``gaiadr1.tmass_original_valid``, with
VizieR (``II/246``) as fallback.

- **HISPECDRP_GAIA_BACKEND** (Optional)
  ``auto`` (default), ``tap``, or ``vizier``. ``auto`` tries ESA TAP then VizieR;
  ``tap`` / ``vizier`` force a single backend.

- **HISPECDRP_VIZIER_MIRRORS** (Optional)
  Comma-separated VizieR hostnames to try, in order. Default: the CDS, NAOJ, CfA,
  INASAN, IUCAA and IDIA mirrors. Set this to a single hostname to pin every catalog
  query to a local or institutional mirror (for example an on-site Gaia DR3 server).

- **HISPECDRP_VIZIER_TIMEOUT** (Optional)
  Per-request timeout in seconds. Default: 3. Values that are not positive numbers are
  ignored. Raise it if a slow but working mirror needs more time to respond.