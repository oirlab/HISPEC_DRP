PHOENIX Line Masks
==================

A recovery test builds its line mask from the same PHOENIX model that was
injected. The spectrum is retrieved from the model parameters with
:func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_template`.

.. raw:: html

   <p class="download-notebook">
     <a class="download-notebook-btn"
        href="../../_static/notebooks/phoenix_line_mask.ipynb"
        data-notebook-download="phoenix_line_mask.ipynb"
        download="phoenix_line_mask.ipynb">Download as notebook</a>
   </p>

The algorithm is described in :doc:`../../algorithms/stellar_line_masks`.

Making the mask
---------------

Replace ``/path/to/test_data/phoenix_line_mask`` with an absolute directory
outside this repository.

.. code-block:: python

   import os
   from pathlib import Path

   OUT = Path("/path/to/test_data/phoenix_line_mask")
   OUT.mkdir(parents=True, exist_ok=True)
   os.environ.setdefault("HISPECDRP_CACHE", str(OUT / "cache"))
   os.environ.setdefault("KOA_CALIBRATION_CACHE", str(OUT / "koa_calibration_cache"))
   os.environ["HISPECDRP_KOA_CONNECT_REMOTE"] = "false"
   print("OUT", OUT)
   print("HISPECDRP_CACHE", os.environ["HISPECDRP_CACHE"])

.. code-block:: python

   from hispecdrp.primitives.utils.ccf.line_masks import (
       get_line_mask_path,
       make_line_mask_from_template,
       plot_line_quantities,
   )
   from hispecdrp.primitives.utils.phoenix import get_phoenix_template

   template = {"teff": 3000, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}
   wave, flux = get_phoenix_template(template)
   make_line_mask_from_template(template, min_prominence=0.01, max_match_distance=200.0)
   mask_path = get_line_mask_path(template)
   print(mask_path)

``get_phoenix_template`` downloads the PHOENIX spectrum into
``$HISPECDRP_CACHE/phoenix/`` if it is not already there.
``make_line_mask_from_template`` writes
``$HISPECDRP_CACHE/line_masks/stars/<phoenix stem>.mask.fits``.

Cuts used by the RV recovery test
---------------------------------

The mask keeps every line found in the PHOENIX spectrum. The CCF then applies
the cuts of the recovery test:

* prominence at least 0.04
* depth at least 0.02
* asymmetry at most 0.2
* line width at most 5 km/s
* tilt at most 0.5
* no minimum line separation

:func:`~hispecdrp.primitives.utils.ccf.line_masks.plot_line_quantities` plots
those quantities and marks the cuts.

.. code-block:: python

   plot_line_quantities(
       mask_path,
       0.04,
       0.02,
       0.2,
       5.0,
       0.5,
       OUT / "phoenix_line_quantities.png",
       title=mask_path.name,
       min_line_sep=0.0,
   )

.. figure:: ../../_static/images/simulations/phoenix_line_quantities.png
   :alt: Line prominence, depth, asymmetry, width and tilt of the PHOENIX mask
   :width: 100%

   Expected line-quantity plot from the example above. Colored points pass the
   RV recovery cuts; gray points are rejected.
