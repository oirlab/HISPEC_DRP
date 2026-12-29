Simulations
===========

The module :mod:`hispecdrp.simulations` builds synthetic HISPEC data products based on the Zemax model of the instrument.

There are three simulators, one for each level of data:

.. toctree::
   :maxdepth: 1

   simulate_ramp
   simulate_L0
   simulate_L1

Simulations require calibrations which are also generated with the Zemax model.

.. toctree::
   :maxdepth: 1

   zemax_calibrations

To simulate an exposure and run it through the pipelines:

.. toctree::
   :maxdepth: 1

   e2e
