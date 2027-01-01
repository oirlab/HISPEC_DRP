================
Stage 2 Pipeline
================

Overview
--------
**Input:** Level 1 (uncalibrated spectra) data.

**Output:** Level 2 (calibrated spectra) data.

The stage 2 pipeline converts level 1 (uncalibrated spectra) data into level 2 (calibrated spectra) data. It corrects the blaze, subtracts the sky, computes the barycentric correction and measures the stellar RV with a CCF (see :doc:`../algorithms/stellar_rvs_ccf`).

Documentation
-------------

.. autoclass:: hispecdrp.pipelines.stage2.stage2_pipeline.Stage2Pipeline
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index: