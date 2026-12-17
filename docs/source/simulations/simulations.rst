Simulations
===========

The :mod:`hispecdrp.simulations` package builds synthetic HISPEC exposures and
reduces them with the same Stage 0–2 pipelines used on real data.

There are three simulators, one for each level of data:

.. toctree::
   :maxdepth: 1

   simulate_ramp
   simulate_L0
   simulate_L1

They share the same assumptions about the instrument, the sources in each fiber, the star, and the
calibrations a simulation is reduced with:

.. toctree::
   :maxdepth: 1

   instrument_model
   fiber_sources
   stellar_templates
   zemax_calibrations

Start with the short worked example:

.. toctree::
   :maxdepth: 1

   basic_usage

Additional runnable examples (simulation workflows and pipeline tests):

.. toctree::
   :maxdepth: 2

   examples/examples

For lower-level rate-map builders without the full pipeline, see also
:doc:`../quickstart/create_simulations`.

Reference
---------

.. toctree::
   :maxdepth: 1

   limitations
